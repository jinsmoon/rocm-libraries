# Single-stage GL2 prefetch placement A/B (gfx1250), experiment E38

Experiment set, not for merge. Pure prefetch moves on single-stage bodies without a ds-free gap. Every variant keeps develop's schedule; the
StinkyTofu experiment option `PrefetchMove` moves only the prefetches after scheduling and wait-count insertion.
Four kernels per client run (dev, m1, m2, m3), forward and reverse order.

| variant | `PrefetchMove` | position of the prefetches in the final asm |
|---|---|---|
| dev | 0 | develop: in front of the ds_loads of a burst |
| m1 | 1 | behind the ds_loads that follow them, in front of their wait |
| m2 | 2 | behind the last WMMA / ds_load in front of the tensor_load (in front of the barrier) |
| m3 | 3 | directly in front of the tensor_load |

| kernel | prefetch -> tensor_load, StinkyTofu cycles (dev / m1 / m2 / m3) |
|---|---|
| c14_s2 | 199 / 192 / 13 / 1 |
| c15_s3 | 201 / 194 / 25 / 1 |
| w96_mab_bbs | 206 / 199 / 26 / 1 |
| mab_bbs | 199 / 194 / 25 / 1 |
| aa_c14_pgl0 | c14_s2 with PrefetchGL2 0: no prefetch, the four variants are the same kernel (A/A) |

`check` reports for each variant whether only the prefetches moved. The kernels and settings are those of the
E25 / E26 sets (branch users/jinsmoon/pf-place-e25), stored in `sets/e38/src/`, so `make` needs no `--oob-root`.
The configs are committed; `make` is only needed to regenerate them.

StinkyTofu changed on this branch: rebuild rocisa first.
```bash
git fetch origin users/jinsmoon/pf-move-e38 && git switch users/jinsmoon/pf-move-e38
cd projects/hipblaslt/tensilelite && invoke rocisa
cd tensilelite/Utilities/tensile_generator/PrefetchPlaceAB
python3 prefetch_place_ab.py check            # optional CPU check
python3 prefetch_place_ab.py build
python3 prefetch_place_ab.py run [--launcher "<GPU guard command> --"]   # repeat until status = done
python3 prefetch_place_ab.py status
python3 prefetch_place_ab.py collect          # results-e38/rounds.csv, results-e38/summary.csv
```
Predictions (registered before the run; + = the variant is faster than dev):
- m3-c14: c14_s2 clearly slower with m3 (E26: -3.03 %). m3-c15: c15_s3 slower. m3-mab: w96_mab_bbs, mab_bbs
  within noise.
- m1-floor: no kernel worse than -0.5 % with m1. m1-gain: m1 faster (model +0.35 .. +0.50 %, expected inside the
  A/A margin on most).
- m2-c14: c14_s2 clearly slower with m2. m2-mab: w96_mab_bbs, mab_bbs within noise.
What it decides: where the prefetch goes when a stage has no ds-free gap. m1-floor holding makes "behind the ds
burst" the rule; m2-c14 failing means the barrier wait absorbs the prefetch requests.

The client uses device 0 of what it sees (ROCR_VISIBLE_DEVICES, or the launcher). One GPU job at a time.
Bring back `results-e38/rounds.csv` and `results-e38/summary.csv`.
