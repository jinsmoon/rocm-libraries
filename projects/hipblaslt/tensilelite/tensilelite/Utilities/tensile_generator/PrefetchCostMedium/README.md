# GL2 prefetch cost and benefit on the medium perf kernels (gfx1250)

A GL2 prefetch costs issue slots and schedule changes (its address VALUs, `s_set_vgpr_msb`,
split `s_wait_dscnt`) and brings its tile into GL2 ahead of the `tensor_load` that reads it.
PrefetchGL2 0 against the default only shows the net of the two. This set separates them on the
medium perf kernels (`perf_yamls/gfx1250/medium`: bbs, f8, mxf4; single-stage loop body, HalfPLR
0, PrefetchGL2 2, 2048 x 2048 x 65536) with a third kernel that keeps the cost and drops the
benefit.

## Kernels per config

One ForkParameters group builds each perf kernel three ways, measured in one Tensile client run:

| label | fork | time |
|---|---|---|
| `ref` | PrefetchGL2 2 (the perf YAML) | base + cost - benefit |
| `probe` | PrefetchGL2 2, `StinkyTofuParameters: {Gl2PrefetchProbe: 1}` | base + cost |
| `pgl0` | PrefetchGL2 0, `StinkyTofuParameters: {Gl2PrefetchProbe: 0}` | base |

`Gl2PrefetchProbe 1` (experiment only, `Components/GL2Prefetch.py` `costProbe`) sets the prefetch
address increment to 0. Every prefetch then fetches the lines of the first one again (tile 0 of
the workgroup, loaded by the prologue, so the address stays valid: these prefetches are
non-speculative). The kernel keeps every prefetch instruction, its address code, its schedule and
its GL2 requests, but no prefetch brings a tile ahead. The 0 is written `lit(0)` where the
increment was a literal, so the code keeps its size. `Gl2PrefetchProbe 0` changes nothing; it only
tags the pgl0 kernel name (`_STP_Gl2PrefetchProbe0`, the probe `_STP_Gl2PrefetchProbe1`).

## Configs (`configs/`)

`configs/<kernel>.yaml` (fwd: ref, probe, pgl0) and `configs/<kernel>_rev.yaml` (rev: pgl0, probe,
ref), written by `prefetch_cost_medium.py make` from the perf YAML:

- the perf YAML's kernel, problem size and `GlobalParameters` (warm-ups, enqueues per sync, data
  init, host timer, default sleep);
- changed settings: `NumBenchmarks 4` (round 0 is dropped, rounds 1-3 are used), one result row
  per round, every solution printed, no validation, and `RotatingBufferSize 1024` for every kernel
  (the bbs and mxf4 perf YAMLs already use it; f8 has none), so each kernel reads A and B from HBM;
- `PrefetchGL2` leaves the fork list for the group above.

`prefetch_cost_medium.py check` (CPU only) builds each fwd config with `Tensile --cpu-only` and
checks: three kernels (ref, probe, pgl0); the probe's main loop is the same as ref's and its
address increment differs; ref has prefetches in the main loop and pgl0 has none. It lists every
other probe line that differs from ref (for mxf4: two `s_prefetch_inst_pc_rel` in the epilogue,
placed by StinkyTofu's code size estimate).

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
| `benefit_pct` | probe / ref - 1 | time their distance saves |
| `net_pct` | pgl0 / ref - 1 | what PrefetchGL2 2 wins over PrefetchGL2 0 |

Median over rounds 1-3 of fwd and rev. A metric is a difference only when |median| >= 0.5 % and
all six rounds have the same sign; otherwise "within noise".

The probe prefetches hit the same lines (tile 0) in every iteration, where the default prefetches
move along K. If the probe looks odd, check GL2 stalls before reading its cost.
