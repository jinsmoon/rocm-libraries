#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Single-stage GL2 prefetch placement A/B: develop (dev) vs pure prefetch moves (m1, m2, m3).

Each kernel config builds one kernel once per variant in one Tensile client run (one StinkyTofuParameters
fork). Every variant keeps develop's schedule; the StinkyTofu experiment option PrefetchMove moves only the
prefetches after scheduling:
  dev  the kernel as develop builds it
  m1   PrefetchMove 1: behind the ds_loads that follow the prefetches, in front of their wait
  m2   PrefetchMove 2: behind the last WMMA / ds_load in front of the tensor_load (in front of the barrier)
  m3   PrefetchMove 3: directly in front of the tensor_load
A set is sets/<name>/kernels.csv and sets/<name>/configs/ (--set <name>, default e38; output dirs
results-<name>, check-<name>). kernels.csv lists the kernels: a perf YAML (path under tensile_generator/), an
OOB config (oob:<name>, read from --oob-root at make time) or a stored config (config:<path under this
directory>). Settings: the source's, with the overrides below; forward and reverse order; rounds 1+ (round 0
dropped). Metric <variant>_gain_pct = dev / variant - 1 (+ = the variant is faster).
Cold GL2: RotatingBufferSize is raised to at least ROTATING_MB so each launch reads inputs the previous launch
did not leave in GL2; check reports, per kernel, the input bytes, the rotating copies, and whether the run is
cold (two or more copies, or inputs of at least twice the GL2 capacity).

  make                 write configs/<kernel>.yaml and configs/<kernel>_rev.yaml (CPU)
  check   [NAME ...]   Tensile --cpu-only per fwd config: one kernel per variant, whether only the prefetches
                       moved, prefetch -> tensor_load cycles of each (StinkyTofu cycle notes) (CPU)
  build   [NAME ...]   Tensile --build-only for every config not built yet (no GPU run)
  status               pending / built / done / failed per config
  run     [NAME ...]   one client launch per named config; no name = the next pending one
                       (--launcher "CMD ..." prefixes the client command)
  collect              rounds.csv and summary.csv

The client always uses device 0 of what it sees: choose the GPU with ROCR_VISIBLE_DEVICES before run.
This script does not check who else uses the GPU. Ctrl-C / SIGTERM are passed to the client.
"""
import argparse
import csv
import os
import pathlib
import re
import shlex
import signal
import statistics
import subprocess
import sys
import time

import yaml

HERE = pathlib.Path(__file__).resolve().parent
GENERATOR = HERE.parent
TENSILE_DIR = HERE.parents[2]  # .../tensilelite/tensilelite
TENSILE = TENSILE_DIR / "bin" / "Tensile"
CLIENT = TENSILE_DIR.parent / "build_tmp" / "tensilelite" / "client" / "tensilelite-client"
SET_DIR = HERE  # set by --set
CONFIGS = HERE / "configs"

VARIANTS = [{}, {"PrefetchMove": 1}, {"PrefetchMove": 2}, {"PrefetchMove": 3}]  # the first is the reference
LABELS = ["dev", "m1", "m2", "m3"]
ROTATING_MB = 1024
GL2_MB = 192  # gfx1250 MI450: 96 MB per AID, two AIDs
OVERRIDES = {"NumBenchmarks": 4, "CSVMergeSameProblemID": False, "PrintWinnersOnly": False,
             "NumElementsToValidate": 0, "NumElementsToValidateWinner": 0,
             "SkipSlowSolutionRatio": 0.0, "KeepBuildTmp": False}


def load(path):
    return yaml.load(open(path), Loader=yaml.CSafeLoader)


def kernels():
    return list(csv.DictReader(open(SET_DIR / "kernels.csv")))


def kernel_names():
    return [k["name"] for k in kernels()]


def cmd_make(a):
    CONFIGS.mkdir(exist_ok=True)
    for k in kernels():
        if k["source"].startswith("config:"):
            src = HERE / k["source"][7:]  # a config of an earlier set: same kernel, this set's variants
        elif k["source"].startswith("oob:"):
            if not a.oob_root:
                raise SystemExit(f"{k['name']}: needs --oob-root")
            src = pathlib.Path(a.oob_root) / k["source"][4:] / "config.yaml"
        else:
            src = GENERATOR / k["source"]
        cfg = load(src)
        gp = dict(cfg["GlobalParameters"], **OVERRIDES)
        gp["RotatingBufferSize"] = max(int(gp.get("RotatingBufferSize") or 0), ROTATING_MB)
        stp = dict(gp.get("StinkyTofuModuleOptions") or {})
        stp.pop("PrefetchMove", None)  # value 0 = develop; the fork below sets it
        if stp:
            gp["StinkyTofuModuleOptions"] = stp
        else:
            gp.pop("StinkyTofuModuleOptions", None)
        problem_type, group = cfg["BenchmarkProblems"][0]
        if k["source"].startswith("config:"):
            group["ForkParameters"] = [f for f in group["ForkParameters"] if "StinkyTofuParameters" not in f]
        if any("StinkyTofuParameters" in f for f in group["ForkParameters"]):
            raise SystemExit(f"{k['name']}: the source already forks StinkyTofuParameters")
        forks = list(group["ForkParameters"])
        head = (f"# Single-stage prefetch placement A/B ({', '.join(LABELS)}): {k['name']}\n"
                f"# Source: {k['source']} ({k['note']}); settings: the source's, {sorted(OVERRIDES)} overridden.\n")
        for suffix, variants, labels in (("", VARIANTS, LABELS), ("_rev", VARIANTS[::-1], LABELS[::-1])):
            group["ForkParameters"] = forks + [{"StinkyTofuParameters": variants}]
            config = {"GlobalParameters": gp, "BenchmarkProblems": [[problem_type, group]]}
            text = head + f"# Order {', '.join(labels)}.\n" + yaml.safe_dump(config, sort_keys=False, width=120)
            (CONFIGS / f"{k['name']}{suffix}.yaml").write_text(text)
        print(f"{k['name']}: {src}")


def config_names(selected=()):
    every = [k + s for k in kernel_names() for s in ("", "_rev")]
    if not selected:
        return every
    picked = []
    for n in selected:
        group = [n, n + "_rev"] if n in kernel_names() else [n] if n in every else None
        if group is None:
            raise SystemExit(f"unknown kernel or config: {n}")
        picked += [c for c in group if c not in picked]
    return picked


def label(solution):
    stp = solution.rpartition("_STP_")[2] if "_STP_" in solution else ""
    for lab, variant in zip(LABELS[1:], VARIANTS[1:]):
        if "".join(f"{k}{v}" for k, v in variant.items()) in stp:
            return lab
    return LABELS[0]


REST_DROP = re.compile(r"\s*(global_prefetch_b8|flat_prefetch_b8|s_set_vgpr_msb|s_wait_alu|s_nop|v_nop)\b")


def rest(loop):
    """The loop without the prefetches and the lines later passes put around them."""
    return [l for l in loop if not REST_DROP.match(l)]


GLOBL = re.compile(r"^\.globl (\S+)$", re.M)
LOOPLABEL = re.compile(r"label_([A-Za-z]+)_[A-Za-z0-9]{16}")
CYCLE = re.compile(r"<This is (\d+)-cycle>")


def main_loop(text):
    lines = text.split("\n")
    b = lines.index("label_LoopBeginL:")
    e = next(i for i in range(b, len(lines)) if re.match(r"label_LoopEndL\b", lines[i]))
    return lines[b:e + 1]


def pf_tdm(loop):
    """Smallest prefetch -> next tensor_load distance in StinkyTofu cycle notes (wraps the loop)."""
    pf, tl, last = [], [], 0
    for line in loop:
        m = CYCLE.search(line)
        if not m:
            continue
        c = int(m.group(1))
        last = max(last, c)
        if re.match(r"\s*(global|flat)_prefetch_b8\b", line):
            pf.append(c)
        elif re.match(r"\s*tensor_load_to_lds\b", line):
            tl.append(c)
    if not pf or not tl:
        return None
    return min(min([t for t in tl if t > p], default=min(tl) + last) - p for p in pf)


BPE = {"BBS": (2, 2), "HHS": (2, 2), "F8F8S": (1, 1), "F4F8S": (0.5, 1), "F8F4S": (1, 0.5), "F4F4S": (0.5, 0.5)}


def cold_state(name, kname):
    """Input MB, rotating copies, cold or not, from the fwd config and the kernel name (MX scales ignored)."""
    cfg = load(CONFIGS / f"{name}.yaml")
    rot = int(cfg["GlobalParameters"].get("RotatingBufferSize") or 0)
    final = cfg["BenchmarkProblems"][0][1]["BenchmarkFinalParameters"]
    exact = next(f["ProblemSizes"][0]["Exact"] for f in final if "ProblemSizes" in f)
    m, n, b, k = exact[:4]
    tag = re.match(r"Cijk_[A-Za-z]+_[A-Za-z]+_([A-Z0-9]+?)(?:_|$)", kname)
    bpe_a, bpe_b = BPE.get(tag.group(1) if tag else "", (None, None))
    if bpe_a is None:
        return "inputs ? (unknown type)"
    mb = (m * k * bpe_a + n * k * bpe_b) * b / 2**20
    copies = max(1, -(-rot // max(1, int(mb)))) if rot else 1
    cold = copies >= 2 or mb >= 2 * GL2_MB
    return f"inputs {mb:.0f} MB, rotating {rot} MB -> {copies} copies: {'cold' if cold else 'NOT cold'}"


def cmd_check(a):
    out_root = pathlib.Path(a.out).resolve()
    bad = 0
    for name in a.names or kernel_names():
        out = out_root / name
        if not out.exists():
            out_root.mkdir(parents=True, exist_ok=True)
            with open(out_root / f"{name}.log", "w") as fh:
                subprocess.run([sys.executable, str(TENSILE), "--cpu-only", "--gpu-targets", "gfx1250",
                                str(CONFIGS / f"{name}.yaml"), str(out), "--global-parameters", "KeepBuildTmp=True"],
                               stdout=fh, stderr=subprocess.STDOUT, cwd=TENSILE_DIR.parent)
        loops, kname = {}, ""
        for f in out.glob("1_BenchmarkProblems/*/00_Final/caches/*/source/build_tmp/SOURCE/assembly/*.s"):
            text = f.read_text()
            kname = GLOBL.search(text).group(1)
            loops[label(kname)] = [
                LOOPLABEL.sub(r"label_\1_X", l.split("//")[0].rstrip()) for l in main_loop(text)
            ], pf_tdm(main_loop(text))
        if sorted(loops) != sorted(LABELS):
            print(f"BAD {name}: kernels {sorted(loops)}")
            bad += 1
            continue
        ref = loops[LABELS[0]]
        parts = []
        for lab in LABELS[1:]:
            same = "identical" if loops[lab][0] == ref[0] else (
                "only the prefetches moved" if rest(loops[lab][0]) == rest(ref[0]) else "differs")
            parts.append(f"{lab} {same}")
        print(f"OK  {name}: main loop vs {LABELS[0]}: {', '.join(parts)}; prefetch -> tensor_load "
              f"{' / '.join(f'{lab} {loops[lab][1]}' for lab in LABELS)} sched cyc; {cold_state(name, kname)}")
    sys.exit(1 if bad else 0)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def patch_ini(src, results):
    over = {"results-file": str(results), "device-idx": "0"}
    out = []
    for line in src.read_text().splitlines():
        key = line.split("=", 1)[0]
        if key == "no-results-file":
            continue
        out.append(f"{key}={over.pop(key)}" if key in over else line)
    return "\n".join(out + [f"{k}={v}" for k, v in over.items()]) + "\n"


def built(run_dir):
    return any((run_dir / "build").glob("1_BenchmarkProblems/*/00_Final/**/TensileLibrary*.co"))


def state(run_dir):
    exit_file = run_dir / "exit_code"
    if exit_file.is_file():
        return "done" if exit_file.read_text().strip() == "0" else "failed"
    return "built" if built(run_dir) else "pending"


def cmd_build(a):
    out_root = pathlib.Path(a.out).resolve()
    todo = [c for c in config_names(a.names) if not built(out_root / c)]
    log(f"{len(todo)} config(s) to build")
    failed = []
    for name in todo:
        run_dir = out_root / name
        run_dir.mkdir(parents=True, exist_ok=True)
        log(f"{name}: Tensile --build-only")
        with open(run_dir / "build.log", "w") as fh:
            rc = subprocess.run([sys.executable, str(TENSILE), "--build-only", str(CONFIGS / f"{name}.yaml"),
                                 str(run_dir / "build")], stdout=fh, stderr=subprocess.STDOUT,
                                cwd=TENSILE_DIR.parent).returncode
        if rc != 0 or not built(run_dir):
            log(f"{name}: build FAILED (rc {rc}), see {run_dir / 'build.log'}")
            failed.append(name)
    if failed:
        raise SystemExit(f"build failed: {failed}")


def cmd_status(a):
    out_root = pathlib.Path(a.out).resolve()
    counts = {}
    for name in config_names():
        st = state(out_root / name)
        counts[st] = counts.get(st, 0) + 1
        print(f"{name:24} {st}")
    print("  ".join(f"{k} {v}" for k, v in sorted(counts.items())))


def move_stale(run_dir):
    stale = run_dir / f"stale-{time.strftime('%Y%m%d-%H%M%S')}"
    stale.mkdir()
    for f in ("exit_code", "client.log", "results.csv", "ClientParameters.ini"):
        if (run_dir / f).exists():
            (run_dir / f).rename(stale / f)
    return stale


def cmd_run(a):
    out_root = pathlib.Path(a.out).resolve()
    client = pathlib.Path(a.client).resolve()
    if not client.is_file():
        raise SystemExit(f"client not found: {client} (build it, or pass --client)")
    if a.names:
        todo = config_names(a.names)
    else:
        pending = [c for c in config_names() if state(out_root / c) in ("pending", "built")]
        if not pending:
            log("nothing left: every config is done or failed (see status)")
            return
        todo = pending[:1]
    env = dict(os.environ, HSA_HOTSWAP_DISABLE="1")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(p for p in (str(client.parent.parent),
                                                         os.environ.get("LD_LIBRARY_PATH", "")) if p)
    client_proc, stop = None, []

    def forward(sig, _frame):
        stop.append(sig)
        if client_proc is not None:
            client_proc.send_signal(sig)

    signal.signal(signal.SIGINT, forward)
    signal.signal(signal.SIGTERM, forward)
    for name in todo:
        if stop:
            break
        run_dir = out_root / name
        if state(run_dir) == "done":
            log(f"{name}: done, skipped")
            continue
        if not built(run_dir):
            log(f"STOP: {name} is not built (run build first)")
            sys.exit(2)
        if (run_dir / "exit_code").is_file():
            log(f"{name}: earlier launch moved to {move_stale(run_dir).name}")
        inis = sorted((run_dir / "build").glob("1_BenchmarkProblems/*/00_Final/**/ClientParameters.ini"))
        if len(inis) != 1:
            log(f"STOP: {name}: expected one ClientParameters.ini, found {len(inis)}")
            sys.exit(2)
        ini = run_dir / "ClientParameters.ini"
        ini.write_text(patch_ini(inis[0], run_dir / "results.csv"))
        log(f"{name}: client")
        with open(run_dir / "client.log", "w") as fh:
            client_proc = subprocess.Popen(shlex.split(a.launcher) + [str(client), "--config-file", str(ini)], env=env,
                                           stdout=fh, stderr=subprocess.STDOUT)
            if stop:
                client_proc.send_signal(stop[0])
            rc = client_proc.wait()
            client_proc = None
        if rc < 0:
            log(f"STOP: {name}: client stopped by signal {-rc}, outputs moved to {move_stale(run_dir).name}")
            sys.exit(128 - rc)
        (run_dir / "exit_code").write_text(f"{rc}\n")
        log(f"{name}: exit {rc}")
        if rc != 0:
            log(f"STOP: client exited {rc}, see {run_dir / 'client.log'}. Report; do not retry.")
            sys.exit(rc)
    if stop:
        log(f"STOP: signal {stop[0]}, no further config launched")
        sys.exit(128 + stop[0])
    left = sum(state(out_root / c) in ("pending", "built") for c in config_names())
    log(f"{left} config(s) left")


HEADER = "run,problem-progress,solution-progress,"


def client_rows(path):
    lines = path.read_text().splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith(HEADER)), None)
    if start is None:
        raise SystemExit(f"{path}: no client CSV header")
    cols = lines[start].split(",")
    return [dict(zip(cols, next(csv.reader([l])))) for l in lines[start + 1:]
            if re.match(r"^\d+,\d+/\d+,\d+/\d+,", l)]


def cmd_collect(a):
    out_root = pathlib.Path(a.out).resolve()
    rows, summary = [], []
    for name in kernel_names():
        vals = {}
        for suffix in ("", "_rev"):
            if state(out_root / (name + suffix)) != "done":
                continue
            by_run = {}
            for r in client_rows(out_root / (name + suffix) / "client.log"):
                by_run.setdefault(int(r["run"]), {})[label(r["solution"])] = float(r["time-us"])
            order = "rev" if suffix else "fwd"
            for run, t in sorted(by_run.items()):
                if set(t) != set(LABELS):
                    raise SystemExit(f"{name}{suffix}: run {run} has {sorted(t)}")
                row = {"kernel": name, "order": order, "run": run}
                row.update({f"{lab}_us": t[lab] for lab in LABELS})
                for lab in LABELS[1:]:
                    pct = (t[LABELS[0]] / t[lab] - 1) * 100  # + = the variant is faster than the reference
                    row[f"{lab}_gain_pct"] = round(pct, 3)
                    if run >= 1:
                        vals.setdefault(lab, {}).setdefault(order, []).append(pct)
                row["used"] = run >= 1
                rows.append(row)
        for lab, by_order in vals.items():
            both = [v for vs in by_order.values() for v in vs]
            med = statistics.median(both)
            same = all(v > 0 for v in both) or all(v < 0 for v in both)
            summary.append({"kernel": name, "variant": lab,
                            "fwd_median_pct": round(statistics.median(by_order["fwd"]), 3) if "fwd" in by_order else "",
                            "rev_median_pct": round(statistics.median(by_order["rev"]), 3) if "rev" in by_order else "",
                            "median_pct": round(med, 3), "rounds": len(both), "min_pct": round(min(both), 3),
                            "max_pct": round(max(both), 3), "same_sign": same,
                            "verdict": ("difference" if same and abs(med) >= 0.5 else "within noise")
                            + ("" if len(by_order) == 2 else " (one order only)")})
    if not summary:
        raise SystemExit(f"no finished config under {out_root}")
    for fname, data in (("rounds.csv", rows), ("summary.csv", summary)):
        with open(out_root / fname, "w", newline="") as fh:
            w = csv.DictWriter(fh, list(data[0]))
            w.writeheader()
            w.writerows(data)
    for s in summary:
        print(f"{s['kernel']:12} {s['variant']}_gain median {s['median_pct']:>7} [{s['min_pct']}, {s['max_pct']}] "
              f"fwd {s['fwd_median_pct']} rev {s['rev_median_pct']}  {s['verdict']}")
    print(f"-> {out_root / 'summary.csv'}, {out_root / 'rounds.csv'}")


def main():
    global SET_DIR, CONFIGS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", default="e38", help="kernel set under sets/ (default: e38)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("make")
    s.add_argument("--oob-root", help="directory with <oob name>/config.yaml (make only)")
    s.set_defaults(fn=cmd_make)
    for name, fn in (("check", cmd_check), ("build", cmd_build), ("run", cmd_run)):
        s = sub.add_parser(name)
        s.add_argument("names", nargs="*")
        s.add_argument("--out", default=None)
        if name == "run":
            s.add_argument("--client", default=str(CLIENT))
            s.add_argument("--launcher", default="", help="command prefix for the client, e.g. a GPU guard")
        s.set_defaults(fn=fn)
    for name, fn in (("status", cmd_status), ("collect", cmd_collect)):
        s = sub.add_parser(name)
        s.add_argument("--out", default=None)
        s.set_defaults(fn=fn)
    a = p.parse_args()
    SET_DIR = HERE / "sets" / a.set
    CONFIGS = SET_DIR / "configs"
    if hasattr(a, "out") and a.out is None:
        a.out = str(HERE / f"{'check' if a.cmd == 'check' else 'results'}-{a.set}")
    a.fn(a)


if __name__ == "__main__":
    main()
