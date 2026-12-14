#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Main-loop timing of a rocprofv3 ATT capture (the decoder's ui_output_* directory).

Usage: att_loop.py LABEL=UI_DIR [LABEL=UI_DIR ...] [--csv-dir DIR] [--min-stall T] [--tail X]

Input: code.json (one row per instruction: ISA, _, index, source, codeobj, vaddr, hit, latency,
stall, idle) and se*_wv*.json (one traced wave each; instruction tuples [time, type, stall,
duration, code index]). Times are the decoder's clock ticks (gfx clock); compare ticks, not wall
time.

Main loop: the longest run of consecutive code rows whose hit count is at least half the largest
one. Window w of a line = WMMAs before it in the loop body. TDM group = the tensor_load_to_lds
lines of one window (one group per stage; the medium kernels have one).

Per iteration of every traced wave (dropped: iterations that do not run the whole body, the first
iteration of each wave, and iterations longer than --tail x the median):
- iter: ticks from the loop's first line to the next iteration's first line;
- pf -> TDM: ticks from each prefetch to the TDM group (negative: the prefetch issues after it);
- stall by kind, summed over the iteration: s_wait_tensorcnt, s_wait_dscnt, s_barrier_wait -3 /
  -1, and the issue stall of the prefetches, the tensor_loads, the ds_loads and the WMMAs.
A prefetch or tensor_load that waits to issue (its request path busy) shows as pf / tdm stall; a
tensor_load whose data comes late, as wait_tensor stall. Prints medians over iterations except
stalls (means: mostly zero with a long tail), then every line with a mean stall of at least
--min-stall ticks.

ATT artifact (AIHPBLAS-5466): a tensor_load right after s_barrier_wait gets about 500 ticks more
s_wait_tensorcnt in ATT than without tracing. The medium kernels have that pattern in every
placement; the script says so, and wait_tensor should then be compared between variants only.
"""
import argparse
import csv
import json
import pathlib
import statistics

KINDS = ("wait_tensor", "wait_ds", "bar_wait3", "bar_wait1", "pf", "tdm", "ds_load", "wmma", "other")


def kind(isa):
    parts = isa.split()
    op = parts[0] if parts else ""
    if op.startswith("v_wmma"):
        return "wmma"
    if op == "tensor_load_to_lds":
        return "tdm"
    if op in ("global_prefetch_b8", "flat_prefetch_b8"):
        return "pf"
    if op.startswith("ds_load"):
        return "ds_load"
    if op == "s_wait_tensorcnt":
        return "wait_tensor"
    if op == "s_wait_dscnt":
        return "wait_ds"
    if op == "s_barrier_wait":
        return "bar_wait3" if len(parts) > 1 and parts[1] in ("0xfffd", "-3") else "bar_wait1"
    return "other"


def loop_body(code):
    hits = [r[6] for r in code]
    hot = max(hits) / 2
    best, run = (0, -1), None
    for i, h in enumerate(hits):
        if h >= hot:
            run = (run[0], i) if run else (i, i)
            if run[1] - run[0] > best[1] - best[0]:
                best = run
        else:
            run = None
    return best


class Body:
    def __init__(self, code):
        self.start, self.end = loop_body(code)
        lines = range(self.start, self.end + 1)
        self.isa = {i: code[i][0] for i in lines}
        self.kind = {i: kind(s) for i, s in self.isa.items()}
        self.win, w = {}, 0
        for i in lines:
            self.win[i] = w
            if self.kind[i] == "wmma":
                w += 1
        self.nwin = w
        self.tdm = [i for i in lines if self.kind[i] == "tdm"]
        self.pfs = [i for i in lines if self.kind[i] == "pf"]
        # The previous real instruction of each tensor_load (pseudo rows such as labels have no ISA).
        prev = {}
        last = None
        for i in lines:
            if self.kind[i] == "tdm":
                prev[i] = last
            if self.isa[i].strip() and not self.isa[i].strip().startswith(("//", ";")):
                last = i
        self.after_barrier = [t for t, p in prev.items() if p is not None and
                              self.isa[p].split()[0] == "s_barrier_wait"]


def iterations(wave, body):
    """Yield ({code index: (time, stall)}, next iteration's start time) per complete iteration."""
    cur = None
    for t, _, stall, _, idx in wave["instructions"]:
        if idx == body.start:
            if cur is not None and len(cur) == body.end - body.start + 1:
                yield cur, t
            cur = {}
        if cur is not None and body.start <= idx <= body.end:
            cur[idx] = (t, stall)
        elif cur is not None:
            cur = None


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def analyze(ui_dir, tail):
    code = json.loads((ui_dir / "code.json").read_text())["code"]
    body = Body(code)
    rec = {"iter": [], "pf_tdm": {p: [] for p in body.pfs}, "stall": {k: [] for k in KINDS},
           "line_stall": {}, "dropped": 0, "waves": 0}
    waves = [list(iterations(json.loads(wf.read_text())["wave"], body))
             for wf in sorted(ui_dir.glob("se*_wv*.json"))]
    rec["waves"] = sum(bool(w) for w in waves)
    lengths = [t - it[body.start][0] for w in waves for it, t in w[1:]]
    limit = tail * med(lengths) if tail and lengths else None
    first_tdm = body.tdm[0] if body.tdm else None
    for its in waves:
        for it, t_next in its[1:]:
            ticks = t_next - it[body.start][0]
            if limit and ticks > limit:
                rec["dropped"] += 1
                continue
            rec["iter"].append(ticks)
            if first_tdm is not None:
                for p in body.pfs:
                    rec["pf_tdm"][p].append(it[first_tdm][0] - it[p][0])
            sums = {k: 0 for k in KINDS}
            for i, (_, stall) in it.items():
                sums[body.kind[i]] += stall
                rec["line_stall"].setdefault(i, []).append(stall)
            for k in KINDS:
                rec["stall"][k].append(sums[k])
    return body, rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="LABEL=UI_DIR")
    ap.add_argument("--csv-dir", type=pathlib.Path)
    ap.add_argument("--min-stall", type=float, default=5.0)
    ap.add_argument("--tail", type=float, default=3.0,
                    help="drop iterations longer than TAIL x the median (0 keeps all); the medium kernels "
                         "spread 0.5-2.2 x the median, with about one 7-9 x outlier per trace")
    args = ap.parse_args()
    rows, line_rows = [], []
    for spec in args.inputs:
        label, d = spec.split("=", 1)
        body, rec = analyze(pathlib.Path(d), args.tail)
        n = len(rec["iter"])
        if not n:
            print(f"== {label}: no complete loop iteration in {d}")
            continue
        stall = {k: statistics.fmean(v) for k, v in rec["stall"].items()}
        pf_tdm = [round(med(rec["pf_tdm"][p])) for p in body.pfs]
        print(f"== {label}: {rec['waves']} wave(s), loop lines {body.start}-{body.end}, {body.nwin} "
              f"windows, TDM w{[body.win[t] for t in body.tdm]}, prefetch w{[body.win[p] for p in body.pfs]}, "
              f"{n} iterations ({rec['dropped']} dropped above {args.tail} x median)")
        mean = statistics.fmean(rec["iter"])
        se = statistics.stdev(rec["iter"]) / n ** 0.5 if n > 1 else float("nan")
        print(f"   iter median {med(rec['iter']):.0f} mean {mean:.0f} +- {se:.0f} (SE) ticks; "
              f"prefetch -> TDM {pf_tdm} ticks")
        print("   stall/iter " + " ".join(f"{k}={v:.1f}" for k, v in stall.items()))
        if body.after_barrier:
            print("   note: tensor_load right after s_barrier_wait (ATT adds ~500 ticks to its "
                  "s_wait_tensorcnt): compare wait_tensor between variants only")
        rows.append({"label": label, "iterations": n, "iter_ticks": round(med(rec["iter"])),
                     "iter_mean": round(mean, 1), "iter_se": round(se, 1),
                     "pf_to_tdm_ticks": " ".join(map(str, pf_tdm)),
                     **{f"stall_{k}": round(v, 1) for k, v in stall.items()}})
        for i, xs in sorted(rec["line_stall"].items()):
            m = statistics.fmean(xs)
            if m < args.min_stall:
                continue
            p90 = statistics.quantiles(xs, n=10)[-1] if len(xs) > 1 else xs[0]
            print(f"   line {i} w{body.win[i]:<3} {body.isa[i][:34]:34s} mean {m:7.1f} p90 {p90:6.0f}")
            line_rows.append({"label": label, "line": i, "window": body.win[i], "isa": body.isa[i],
                              "mean_stall": round(m, 1), "p90_stall": round(p90)})
    if args.csv_dir and rows:
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        for name, rs in (("att_loop.csv", rows), ("att_lines.csv", line_rows)):
            if rs:
                with open(args.csv_dir / name, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rs[0]))
                    w.writeheader()
                    w.writerows(rs)


if __name__ == "__main__":
    main()
