# GL2 prefetch cost and benefit on the medium perf kernels (gfx1250)

A GL2 prefetch costs issue slots and schedule changes (its address VALUs, `s_set_vgpr_msb`,
split `s_wait_dscnt`) and brings its tile into GL2 ahead of the `tensor_load` that reads it.
PrefetchGL2 0 against the default only shows the net of the two. This set separates them on the
medium perf kernels (`perf_yamls/gfx1250/medium`: bbs, f8, mxf4; single-stage loop body, HalfPLR
0, PrefetchGL2 2, 2048 x 2048 x 65536) with a third kernel that keeps the cost and drops the
benefit, and a fourth that also drops the prefetch instructions, which splits the cost into the
address code and the prefetches themselves; a fifth keeps the prefetch instructions with one GL2
line each, which splits the prefetch part into what comes with the instructions and what grows
with their requests. ref, probe, nopf and line are built for three placements of
the prefetches, to see whether the prefetch part depends on where they sit against the
`tensor_load`.

## Kernels per config

One ForkParameters group builds each perf kernel thirteen ways, measured in one Tensile client run:
ref, probe, nopf and line for each placement below, and pgl0.

| label | fork | time |
|---|---|---|
| `ref` | PrefetchGL2 2 (the perf YAML) | base + code + prefetch - benefit |
| `probe` | PrefetchGL2 2, `StinkyTofuParameters: {Gl2PrefetchProbe: 1}` | base + code + prefetch |
| `nopf` | probe + `RemoveScheduledInstructions: global_prefetch_b8` | base + code |
| `line` | PrefetchGL2 2, `StinkyTofuParameters: {Gl2PrefetchProbe: 2}` | base + code + prefetch instructions, one line each |
| `pgl0` | PrefetchGL2 0, `StinkyTofuParameters: {Gl2PrefetchProbe: 0}` | base |

code is the prefetch address and guard code and the schedule changes it brings; prefetch is the
`global_prefetch_b8` instructions themselves and their GL2 requests. line is the probe with every
thread of a workgroup on the same chunk index (only the start address before the loop changes):
the main loop is the probe's, but each prefetch instruction requests one line instead of one per
lane.

| placement | `StinkyTofuParameters` | labels | prefetches |
|---|---|---|---|
| 0 | (none) | `ref`, `probe`, `nopf`, `line` | develop: pinned to the stage barrier as first planned |
| 1 | `SingleStagePrefetchPlace: 1` | `ref_p1`, `probe_p1`, `nopf_p1`, `line_p1` | pinned to the barrier the stage's ds_loads end at, right in front of the `tensor_load` |
| 2 | `SingleStagePrefetchPlace: 2` | `ref_p2`, `probe_p2`, `nopf_p2`, `line_p2` | as 1, each prefetch after its `tensor_load` |

`SingleStagePrefetchPlace` is a StinkyTofu experiment option (single-stage loop bodies only). If
the prefetch requests delay the `tensor_load`'s, prefetch_pct falls from placement 1 to 0 to 2
(prefetch to load: short, longer, after it); if it does not move, the cost is elsewhere (the
prefetch issue itself or GL2).

`Gl2PrefetchProbe 1` (experiment only, `Components/GL2Prefetch.py` `costProbe`) sets the prefetch
address increment to 0. Every prefetch then fetches the lines of the first one again (tile 0 of
the workgroup, loaded by the prologue, so the address stays valid: these prefetches are
non-speculative). The kernel keeps every prefetch instruction, its address code, its schedule and
its GL2 requests, but no prefetch brings a tile ahead. The 0 is written `lit(0)` where the
increment was a literal, so the code keeps its size. `Gl2PrefetchProbe 0` changes nothing; it only
tags the pgl0 kernel name (`_STP_Gl2PrefetchProbe0`, the probe `_STP_Gl2PrefetchProbe1`).

`RemoveScheduledInstructions` (StinkyTofu, experiment only) takes the probe's
`global_prefetch_b8` out after the scheduler and waitcnt insertion, before the passes that read
the final order (cluster barrier, VGPR MSB, `s_wait_alu`, `s_delay_alu`, hazards). nopf thus
keeps the probe's schedule, address code and guard code, with no prefetch and no GL2 request; the
`s_set_vgpr_msb` and `s_wait_alu` the prefetches needed go away with them. The kernel entry
prologue's `global_prefetch_b8` (every gfx1250 kernel has one, pgl0 too) is added later and kept.

## Configs (`configs/`)

`configs/<kernel>.yaml` (fwd: ref, probe, nopf, line, ref_p1, ..., line_p2, pgl0) and
`configs/<kernel>_rev.yaml` (the reverse), written by `prefetch_cost_medium.py make` from the perf
YAML:

- the perf YAML's kernel, problem size and `GlobalParameters` (warm-ups, enqueues per sync, data
  init, host timer, default sleep);
- changed settings: `NumBenchmarks 4` (round 0 is dropped, rounds 1-3 are used), one result row
  per round, every solution printed, no validation, and `RotatingBufferSize 1024` for every kernel
  (the bbs and mxf4 perf YAMLs already use it; f8 has none), so each kernel reads A and B from HBM;
- `PrefetchGL2` leaves the fork list for the group above.

`prefetch_cost_medium.py check` (CPU only) builds each fwd config with `Tensile --cpu-only` and
checks: thirteen kernels; for each placement, the probe's and line's main loops are the same as
ref's, line has the one-line start address, the probe's
address increment differs, ref has prefetches in the main loop, nopf has only the entry
prologue's prefetch and its main loop is the probe's without the prefetches (the
`s_set_vgpr_msb`, `s_wait_alu`, `s_delay_alu`, `s_wait_xcnt` and `s_nop` lines, which the passes
after the scheduler rewrite, are set aside). It lists every other probe line that differs from
ref (for mxf4: two `s_prefetch_inst_pc_rel` in the epilogue, placed by StinkyTofu's code size
estimate), the MSB / `s_wait_alu` counts of the probe and nopf main loops, whether the main loop
differs from placement 0, and where each prefetch sits against the first `tensor_load` of the main
loop: `<WMMAs>w/<cycles>c`, the cycles from StinkyTofu's `<N-cycle>` notes, negative after the
load. pgl0 has no prefetch in the main loop.

## Running (GPU host)

The client always runs on device 0 of the GPUs it sees: pick the GPU with
`ROCR_VISIBLE_DEVICES` (or `HIP_VISIBLE_DEVICES`) before `run`. The script does not check who
else uses the GPU; check that yourself before each `run`. Each `run` call without a name
launches one config, so the GPU can be checked between launches.

```bash
cd projects/hipblaslt/tensilelite
invoke rocisa          # once per checkout
invoke build-client    # once per checkout (build_tmp/tensilelite/client/tensilelite-client)
cd tensilelite/Utilities/tensile_generator/PrefetchCostMedium

python3 prefetch_cost_medium.py build                   # all configs (or name some); no GPU run
python3 prefetch_cost_medium.py status                  # pending / built / done / failed
export ROCR_VISIBLE_DEVICES=<gpu>
python3 prefetch_cost_medium.py run                     # the next config that is not done
python3 prefetch_cost_medium.py run <name>...           # named kernels (both orders) or configs
python3 prefetch_cost_medium.py collect
```

- `build` runs `Tensile --build-only` into `results/<config>/build` for every config not built
  yet. It detects the GPU architecture but does not launch kernels.
- `run` copies the build's `ClientParameters.ini` to `results/<config>/` (results file, device
  0) and runs the client once (`client.log`, `results.csv`, `exit_code`).
  - A config not built yet: stop (exit 2).
  - Client error: stop (exit = client exit). The config is `failed` and a nameless `run` skips
    it; naming it re-runs it and keeps the old launch in `stale-*/`.
  - Stop: Ctrl-C, or `kill -TERM <run pid>`. `run` passes the signal to the client, waits for it
    to exit, and never sends SIGKILL. The interrupted launch goes to `stale-*/` with no
    `exit_code`, so the config stays `built` and the next `run` measures it again; no further
    config is launched (exit 128 + signal). To stop between configs instead, let the current
    `run` finish and do not start the next one.
- Order of nameless runs: bbs, f8, mxf4, fwd then rev.

## Results (`collect`)

`results/rounds.csv` (every round) and `results/summary.csv`, one row per kernel and metric; each
metric is a time ratio - 1 in %, from the same round:

| metric | ratio | meaning (+) |
|---|---|---|
| `cost_pct` | probe / pgl0 - 1 | time the prefetches add; the most a better placement can win back |
| `code_pct` | nopf / pgl0 - 1 | time their address and guard code and its schedule add |
| `prefetch_pct` | probe / nopf - 1 | time the prefetch instructions and their GL2 requests add |
| `line_prefetch_pct` | line / nopf - 1 | the same with one GL2 line per prefetch instruction |
| `gain_pN_pct` | ref / ref_pN - 1 | time placement N saves against develop |

Each metric except gain is given per placement: `cost_pct` (placement 0), `cost_p1_pct`,
`cost_p2_pct`, and so on.
| `benefit_pct` | probe / ref - 1 | time their distance saves |
| `net_pct` | pgl0 / ref - 1 | what PrefetchGL2 2 wins over PrefetchGL2 0 |

code_pct + prefetch_pct is about cost_pct. Median over rounds 1-3 of fwd and rev. A metric is a difference only when |median| >= 0.5 % and
all six rounds have the same sign; otherwise "within noise".

The probe prefetches hit the same lines (tile 0) in every iteration, where the default prefetches
move along K. If the probe looks odd, check GL2 stalls before reading its cost. prefetch_pct has
the same caveat: it is the cost of GL2 hits on one tile, not of the default prefetches' misses.

## GL2 counters (`pmc`)

```bash
python3 prefetch_cost_medium.py pmc f8_tn_medium bbs_tn_medium --results results-place --out pmc
```

One `rocprofv3 --pmc` run per kernel over its built fwd config (all ten kernels), with each kernel
dispatched 25 times (20 warm-ups, 5 enqueues, 1 round); the first 10 dispatches of each are
dropped and the median per dispatch is kept. Two counter passes by default, so the client runs
twice per kernel (rocprofv3 replays the application per pass):

1. `GRBM_GUI_ACTIVE GL2C_EA_RDREQ GL2C_EA_RDREQ_LEVEL GL2C_HIT GL2C_MISS`: memory reads, their
   in-flight level (`EA_READ_LATENCY` = level / requests, the mean GL2-to-memory read latency) and
   the GL2 hit rate (`GL2_HIT_RATE`);
2. `GRBM_GUI_ACTIVE GL2C_REQ GL2C_TAG_STALL GL2C_LATENCY_FIFO_FULL GL2C_IB_STALL`: GL2 requests and
   the GL2 request-side stalls.

`--pmc "C1 C2 ..."` (repeatable) replaces the passes. Output: `pmc/<kernel>/pmc.csv` and a table
per kernel. GL2C and GRBM counters are the ones that read non-zero on ROCm 10.2.0; SE/WGP
counters (TCP, TA, GL1, SQ) read 0 there. Compare GRBM_GUI_ACTIVE only within one pass.

## Thread trace (`att`)

```bash
export PF_ATT_DECODER=<dir of librocprof-trace-decoder.so>
python3 prefetch_cost_medium.py att f8_tn_medium probe probe_p1 probe_p2 nopf --results results-place --out att
```

- Decoder: `rocprof-trace-decoder` from rocm-systems `develop` (`projects/rocprof-trace-decoder`),
  which has the gfx1250 prefetch fix (PR 11773); the decoder installed with ROCm may not. Given by
  `--decoder DIR`, `$PF_ATT_DECODER`, or found under `~/trace-decoder`.
- One `rocprofv3 --att --kernel-trace` run per label, `att/<kernel>/<label>/`: the label's exact
  kernel name as the kernel filter, `--kernel-iteration-range [15]` (`--iteration`), 20 warm-ups, 5
  enqueues, 1 round. `--kernel-iteration-range` counts the dispatches of all matched kernels
  together, so several labels cannot share one run. The run stops unless exactly one dispatch of
  the label was traced.
- rocprofv3's default target: SE 0, CU 1, one SIMD, so one wave in detail (`--target-cu`,
  `--simd-select`, `--se-mask` change it).
- After the runs, `att_loop.py` reads every traced label of the kernel (`att/<kernel>/att_loop.txt`,
  `att_loop.csv`, `att_lines.csv`): loop iteration ticks, prefetch-to-`tensor_load` ticks, and the
  stall per iteration by kind: `s_wait_tensorcnt`, `s_wait_dscnt`, `s_barrier_wait`, and the issue
  stall of the prefetches, the `tensor_load`s, the ds_loads and the WMMAs, then every line with a
  mean stall of 5 ticks or more.

Reading it:
- A prefetch or `tensor_load` that waits for its request path to take it shows as `pf` / `tdm`
  issue stall; a `tensor_load` whose data comes late shows as `wait_tensor` stall.
- Use ticks (gfx clock), not dispatch times: a traced dispatch is not a speed measurement, and one
  wave can show no difference where the whole GPU is 1-4 % apart.
- ATT adds about 500 ticks to the `s_wait_tensorcnt` of a `tensor_load` that directly follows
  `s_barrier_wait`. Of the medium kernels only f8 at place 0 has that pattern (`att_loop.py` notes
  it per label); the other labels have a WMMA in between, so do not compare f8 place 0 `wait_tensor`
  with the other labels.
- One wave's iterations spread widely (medium: 0.5-2.2 x the median), so 2-3 % kernel differences
  are below the iteration SE that `att_loop.py` prints; read stalls and distances, not speed.
