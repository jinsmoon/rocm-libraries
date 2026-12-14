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
