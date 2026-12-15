# Single-stage GL2 prefetch placement A/B (gfx1250), experiment E25

Experiment set, not for merge. Compares develop with the StinkyTofu experiment option
`SingleStagePrefetchPlace 3` (the prefetch group of a single-stage loop body pinned to the window of the
last ds_load of the stage its barrier closes) on nine kernels, two kernels per Tensile client run.

| kernel | source | case | prefetch -> tensor_load, StinkyTofu cycles (dev / v3) |
|---|---|---|---|
| bbs_medium | perf_yamls/gfx1250/medium | D > 0 | 38 / 104 |
| f8_medium | perf_yamls/gfx1250/medium | control (value 3 = value 1) | 150 / 77 |
| mxf4_medium | perf_yamls/gfx1250/medium (LocalSplitU 2) | D > 0 | 52 / 120 |
| c12_s5, c18_s0, mxf4_s46 | OOB configs (oob-pool, converted at `make`) | D > 0 | 2 / 93, 2 / 115, 2 / 143 |
| mab_bbs, w96_mab_f8 | perf_yamls/gfx1250{,_96wgp}/mab | D = 0, prefetch moves behind the barrier-window waits | 199 / 1, 213 / 1 |
| mxf8_medium | perf_yamls/gfx1250/medium | A/A: HalfPLR body, value 3 does not apply (asm identical) | 1 / 1 |

Settings: each source's GlobalParameters with NumBenchmarks 4, one row per round, no validation (the OOB
configs carry the oob-pool settings, not the exact-tuning ones), and RotatingBufferSize at least 1024 MB so every
run is cold in GL2 (`check` prints the input size, the rotating copies and the cold state per kernel). Forward (`<kernel>.yaml`, dev then v3) and
reverse (`<kernel>_rev.yaml`) configs; rounds 1-3 are used. The configs are committed; `make` is only needed
to regenerate them.

## Run
StinkyTofu changed on this branch: rebuild rocisa first.
```bash
git fetch origin users/jinsmoon/pf-place-e25 && git switch users/jinsmoon/pf-place-e25
cd projects/hipblaslt/tensilelite && invoke rocisa
cd tensilelite/Utilities/tensile_generator/PrefetchPlaceAB
python3 prefetch_place_ab.py check --out check-e25    # optional CPU check: cycles as in the table above
python3 prefetch_place_ab.py build
python3 prefetch_place_ab.py run [--launcher "<GPU guard command> --"]   # next pending config; repeat to done
python3 prefetch_place_ab.py status
python3 prefetch_place_ab.py collect                  # results/rounds.csv, results/summary.csv
```
The client uses device 0 of what it sees (ROCR_VISIBLE_DEVICES, or the launcher). One GPU job at a time.
Bring back `results/rounds.csv` and `results/summary.csv`. `collect` reports `v3_gain_pct` = dev / v3 - 1
per round (+ = value 3 faster).

## Predictions (registered before the run)
Noise 0.5 %; A/A noise from mxf8_medium. Signs: + = value 3 faster.
- ctl-f8 (ds-flow rule): f8_medium clearly faster with v3 (replicates +1.9 / +2.0 %).
- floor-b (develop floor): bbs_medium, mxf4_medium, c12_s5, c18_s0, mxf4_s46 no worse than −0.5 %.
- r1-b (request overlap): c12_s5, c18_s0, mxf4_s46 faster with v3 (develop puts the prefetch 2 cycles before
  the TDM).
- r1-bbs (request overlap): bbs_medium faster; at most ~0.44 %, expected inconclusive at this noise.
- dist-mab (real distance): mab_bbs, w96_mab_f8 clearly slower with v3 (prefetch behind s_wait_tensorcnt).

What it decides: if floor-b and dist-mab hold, the rule to implement pins at the last ds_load where the stage
has a drain gap (D > 0) and keeps the group before the barrier-run waits where it has none (D = 0). If
dist-mab fails, D = 0 bodies can follow the last ds_load too. If floor-b fails, pinning at the last ds_load is
not safe where D > 0.

## Set e26 (experiment E26, `--set e26`)
Fourteen kernels in `sets/e26/` (kernels.csv, configs/), all cold (RotatingBufferSize 1024 MB; `check` prints it).
Every dev kernel's asm equals develop's.

| kernel | case | prefetch -> tensor_load, StinkyTofu cycles (dev / v3) |
|---|---|---|
| bbs_medium | D > 0, repeat of E25 against a cold A/A | 38 / 104 |
| c8_s0, c17_s7, c20_s4, mxf4_s29 | D > 0 | 3 / 91, 3 / 86, 34 / 86, 27 / 92 |
| c11_s1, c9_s9 | predicted ds end later than the schedule: the prefetch moves next to the TDM | 45 / 2, 46 / 3 |
| c9_s1 | D = 0 (W16), the prefetch moves next to the TDM | 27 / 2 |
| c9_s7 | small move | 78 / 72 |
| c14_s2, c15_s3, w96_mab_bbs | D = 0, memory-bound; the prefetch moves behind the barrier-window waits | 199 / 1, 201 / 1, 206 / 1 |
| mxf8_medium, maf_bbs | A/A: HalfPLR bodies, value 3 does not apply | identical |

```bash
python3 prefetch_place_ab.py --set e26 build
python3 prefetch_place_ab.py --set e26 run [--launcher "<GPU guard command> --"]   # repeat until status = done
python3 prefetch_place_ab.py --set e26 status
python3 prefetch_place_ab.py --set e26 collect          # results-e26/rounds.csv, results-e26/summary.csv
```
Predictions (registered before the run; + = value 3 faster):
- floor-b: bbs_medium, c8_s0, c17_s7, c20_s4, mxf4_s29 no worse than −0.5 %; r1-b: the same kernels faster.
- r1-e: c11_s1, c9_s9, c9_s1 clearly slower (the prefetch lands 2-3 cycles before the TDM; cat 9 is
  concurrency-bound, so the delayed TDM should show).
- floor-c: c14_s2, c15_s3, w96_mab_bbs no worse than −0.5 % (memory-bound, as the MAB kernels in E25).
- floor-e7: c9_s7 no worse than −0.5 %.
What it decides: if r1-e holds, value 3 cannot be the default as is - it needs a guard where the predicted ds end
is not where the schedule ends it (or the scheduler's ds-end prediction must improve). If floor-b and floor-c hold
and r1-e fails, value 3 is safe on every measured kind.
