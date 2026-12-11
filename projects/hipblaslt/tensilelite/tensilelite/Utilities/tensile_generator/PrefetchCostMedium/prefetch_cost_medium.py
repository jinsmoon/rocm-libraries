#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Cost and benefit of the gfx1250 GL2 prefetches on the medium perf kernels.

Each kernel config builds one medium perf kernel four ways in one Tensile client run (one
ForkParameters group):
  ref    PrefetchGL2 2 (the perf YAML)               = base + code + prefetch - benefit
  probe  PrefetchGL2 2, Gl2PrefetchProbe 1           = base + code + prefetch
  nopf   probe, RemoveScheduledInstructions
         global_prefetch_b8                          = base + code
  pgl0   PrefetchGL2 0, Gl2PrefetchProbe 0           = base
The probe keeps every prefetch instruction and its schedule but sets the address increment to 0:
every prefetch fetches the lines of the first one again (GL2 hits), so it brings no tile ahead.
nopf is the probe with its global_prefetch_b8 instructions taken out after scheduling (StinkyTofu
RemoveScheduledInstructions): the same schedule with the address and guard code but no prefetch
instruction and no GL2 request. code = the address/guard code and the schedule it changes;
prefetch = the prefetch instructions themselves and their GL2 requests.
Gl2PrefetchProbe 0 changes nothing; it only tags the pgl0 kernel name (_STP_Gl2PrefetchProbe0).
ref, probe and nopf are built for each prefetch placement (StinkyTofu SingleStagePrefetchPlace,
experiment): 0 = develop (labels ref, probe, nopf); 1 = the prefetch group pinned to the stage
barrier the ds_loads end at, right in front of its tensor_load (ref_p1, probe_p1, nopf_p1); 2 = as
1, and each prefetch after its tensor_load (ref_p2, probe_p2, nopf_p2). If the prefetches delay the
tensor_load's requests, prefetch_pct changes with the placement; gain_pN = ref / ref_pN - 1.
Measurement: the perf YAML's settings, RotatingBufferSize 1024 for every kernel, forward and
reverse order, rounds 1+ (round 0 dropped).

  make                   write configs/<kernel>.yaml and configs/<kernel>_rev.yaml (CPU)
  check   [NAME ...]     Tensile --cpu-only per fwd config: every kernel; per placement probe == ref
                         in the main loop, nopf == probe without its prefetches; pgl0 without
                         prefetches; where the prefetches sit against the tensor_load (CPU)
  build   [NAME ...]     Tensile --build-only for every config not built yet (no GPU run)
  status                 state of every config: pending, built, done, failed
  run     [NAME ...]     one client launch per named config; no name = the next pending one
  collect                per kernel and placement: cost (code + prefetch), benefit, net, gain

A NAME is a kernel (both its configs) or one config (<kernel> or <kernel>_rev).
The client always uses device 0 of what it sees: choose the GPU with ROCR_VISIBLE_DEVICES (or
HIP_VISIBLE_DEVICES) before calling run. This script does not check who else uses the GPU.
Stop run with Ctrl-C or SIGTERM: the signal is passed to the client and run waits for it to exit.

See README.md.
"""
import argparse
import csv
import difflib
import os
import pathlib
import re
import signal
import statistics
import subprocess
import sys
import time

import yaml

HERE = pathlib.Path(__file__).resolve().parent
TENSILE_DIR = HERE.parents[2]  # .../tensilelite/tensilelite
TENSILE = TENSILE_DIR / "bin" / "Tensile"
CLIENT = TENSILE_DIR.parent / "build_tmp" / "tensilelite" / "client" / "tensilelite-client"
CONFIGS = HERE / "configs"
PERF = HERE.parent / "perf_yamls" / "gfx1250" / "medium"

KERNELS = ["bbs_tn_medium", "f8_tn_medium", "mxf4_tn_medium"]
# SingleStagePrefetchPlace values. 0 adds no parameter, so those kernels are the earlier sets'.
PLACES = [0, 1, 2]
KINDS = {"ref": {}, "probe": {"Gl2PrefetchProbe": 1},
         "nopf": {"Gl2PrefetchProbe": 1, "RemoveScheduledInstructions": "global_prefetch_b8"}}


def suffix(place):
    return f"_p{place}" if place else ""


VARIANTS, LABELS = [], []
for _place in PLACES:
    for _kind, _stp in KINDS.items():
        _stp = dict(_stp, **({"SingleStagePrefetchPlace": _place} if _place else {}))
        VARIANTS.append(dict({"PrefetchGL2": 2}, **({"StinkyTofuParameters": _stp} if _stp else {})))
        LABELS.append(_kind + suffix(_place))
VARIANTS.append({"PrefetchGL2": 0, "StinkyTofuParameters": {"Gl2PrefetchProbe": 0}})
LABELS.append("pgl0")
# Settings that differ from the perf YAMLs: rounds 1..3 are used (round 0 is dropped), one result
# row per round, every solution printed, no validation, and the same rotating buffer for every
# kernel (the bbs and mxf4 perf YAMLs use 1024 MB; f8 has none).
OVERRIDES = {"NumBenchmarks": 4, "CSVMergeSameProblemID": False, "PrintWinnersOnly": False,
             "NumElementsToValidate": 0, "NumElementsToValidateWinner": 0,
             "SkipSlowSolutionRatio": 0.0, "KeepBuildTmp": False, "RotatingBufferSize": 1024}


def load(path):
    return yaml.load(open(path), Loader=yaml.CSafeLoader)


def cmd_make(a):
    CONFIGS.mkdir(exist_ok=True)
    for name in KERNELS:
        perf = load(PERF / f"{name}.yaml")
        gp = dict(perf["GlobalParameters"], **OVERRIDES)
        problem_type, group = perf["BenchmarkProblems"][0]
        pgl = [f["PrefetchGL2"] for f in group["ForkParameters"] if "PrefetchGL2" in f]
        if pgl != [[2]]:
            raise SystemExit(f"{name}: expected PrefetchGL2 [2] in the perf YAML, found {pgl}")
        if any("Groups" in f or "StinkyTofuParameters" in f for f in group["ForkParameters"]):
            raise SystemExit(f"{name}: the perf YAML already has Groups or StinkyTofuParameters")
        forks = [f for f in group["ForkParameters"] if "PrefetchGL2" not in f]
        head = (f"# GL2 prefetch cost/benefit: perf_yamls/gfx1250/medium/{name}.yaml, {len(LABELS)} kernels\n"
                f"# (see README.md); settings: the perf YAML's, with {sorted(OVERRIDES)} overridden.\n")
        for suffix, variants in (("", VARIANTS), ("_rev", VARIANTS[::-1])):
            group["ForkParameters"] = forks + [{"Groups": [variants]}]
            config = {"GlobalParameters": gp, "BenchmarkProblems": [[problem_type, group]]}
            order = "fwd: " + ", ".join(LABELS) if not suffix else "rev: " + ", ".join(LABELS[::-1])
            text = head + f"# Order {order}.\n" + yaml.safe_dump(config, sort_keys=False, width=120)
            (CONFIGS / f"{name}{suffix}.yaml").write_text(text)
        print(f"{name}: configs/{name}.yaml, configs/{name}_rev.yaml")


def config_names(selected=()):
    """Config names (<kernel>, <kernel>_rev) in run order: KERNELS order, fwd then rev. A
    selected name is a kernel (both its configs) or one config."""
    every = [k + s for k in KERNELS for s in ("", "_rev")]
    if not selected:
        return every
    picked = []
    for n in selected:
        group = [n, n + "_rev"] if n in KERNELS else [n] if n in every else None
        if group is None:
            raise SystemExit(f"unknown kernel or config: {n}")
        picked += [c for c in group if c not in picked]
    return picked


def names(selected):
    """Kernel names (for check and collect)."""
    unknown = set(selected) - set(KERNELS)
    if unknown:
        raise SystemExit(f"unknown kernels: {sorted(unknown)}")
    return list(selected) or KERNELS


def label(solution):
    """The variant of a kernel name. Naming appends _STP_ and the StinkyTofuParameters, sorted, each
    key followed by its value with the symbols dropped."""
    items = set(solution.rpartition("_STP_")[2].split("_")) if "_STP_" in solution else set()
    if "Gl2PrefetchProbe0" in items:
        return "pgl0"
    kind = ("nopf" if "RemoveScheduledInstructionsglobalprefetchb8" in items
            else "probe" if "Gl2PrefetchProbe1" in items else "ref")
    key = "SingleStagePrefetchPlace"
    place = next((int(i[len(key):]) for i in items if i.startswith(key)), 0)
    return kind + suffix(place)


def asm_of(out):
    return sorted(out.glob("1_BenchmarkProblems/*/00_Final/caches/*/source/build_tmp/SOURCE/"
                           "assembly/*.s"))


LABEL = re.compile(r"label_[A-Za-z0-9]+_[A-Za-z0-9=_-]+")
GLOBL = re.compile(r"^\.globl (\S+)$", re.M)
PREFETCH = re.compile(r"^\s*(global|flat)_prefetch_b8\b", re.M)
# Lines the passes after the scheduler write from the final order (nopf may differ from probe there).
POST_SCHEDULE = re.compile(r"^\s*s_(set_vgpr_msb|wait_alu|delay_alu|wait_xcnt|nop)\b")


# InsertClusterBarrier places the cluster signal by the estimated cycles of the final order
# (Rule 3), so taking the prefetches out can move it by a WMMA or so.
CLUSTER_SIGNAL = {"s_cmp_eq_u32 s[sgprWaveIdx], 0", "s_cbranch_scc0 label_X", "s_barrier_signal -3"}


def code_lines(lines):
    """Instruction lines without comments, labels and the post-scheduler lines."""
    out = []
    for line in lines:
        text = line.split("//")[0].strip()
        if text and not text.endswith(":") and not text.startswith(".") and not POST_SCHEDULE.match(text):
            out.append(text)
    return out


def main_loop(lines):
    begin = lines.index("label_LoopBeginL:")
    end = next(i for i in range(begin, len(lines)) if re.match(r"label_LoopEndL\b", lines[i]))
    return lines[begin:end]


CYCLE = re.compile(r"<This is (\d+)-cycle>")


def placement(loop):
    """Where the main loop's prefetches sit against its first tensor_load: WMMAs and cycles (the
    <N-cycle> notes of StinkyTofu's EstimateAsmCycles) from each prefetch to the load, negative
    when the prefetch follows it."""
    load = next(i for i, l in enumerate(loop) if re.match(r"\s*tensor_load_to_lds\b", l))
    load_cycle = CYCLE.search(loop[load])
    out = []
    for i, l in enumerate(loop):
        if not PREFETCH.match(l):
            continue
        lo, hi = sorted((i, load))
        wmmas = sum(bool(re.match(r"\s*v_wmma", x)) for x in loop[lo:hi])
        cyc = CYCLE.search(l)
        cycles = int(load_cycle.group(1)) - int(cyc.group(1)) if cyc and load_cycle else "?"
        out.append(f"{wmmas if i < load else -wmmas}w/{cycles}c")
    return " ".join(out)


def cmd_check(a):
    out_root = pathlib.Path(a.out).resolve()
    bad = 0
    for name in names(a.names):
        out = out_root / name
        if not out.exists():
            out_root.mkdir(parents=True, exist_ok=True)
            with open(out_root / f"{name}.log", "w") as fh:
                # --global-parameters takes several values, so it goes after the positionals.
                subprocess.run([sys.executable, str(TENSILE), "--cpu-only", "--gpu-targets", "gfx1250",
                                str(CONFIGS / f"{name}.yaml"), str(out),
                                "--global-parameters", "KeepBuildTmp=True"],
                               stdout=fh, stderr=subprocess.STDOUT, cwd=TENSILE_DIR.parent)
        # .s file names are hashed; the full kernel name (with the _STP_ tag) is on the .globl line.
        texts = {}
        for f in asm_of(out):
            text = f.read_text()
            kname = GLOBL.search(text).group(1)
            texts[label(kname)] = LABEL.sub("label_X", text.replace(kname, "K")).splitlines()
        if sorted(texts) != sorted(LABELS) or len(asm_of(out)) != len(LABELS):
            print(f"BAD {name}: expected the kernels {', '.join(LABELS)}, found {len(asm_of(out))} .s "
                  f"({sorted(texts)})")
            bad += 1
            continue
        pgl0 = texts["pgl0"]
        problems, lines = [], []
        # Every kernel starts with one global_prefetch_b8 of address 0 (label_ASM_Start), PrefetchGL2
        # or not: look for the GL2 prefetches in the main loop.
        if PREFETCH.search("\n".join(main_loop(pgl0))):
            problems.append("pgl0 has prefetches in the main loop")
        entry = len(PREFETCH.findall("\n".join(pgl0)))
        for place in PLACES:
            sfx = suffix(place)
            ref, probe, nopf = texts["ref" + sfx], texts["probe" + sfx], texts["nopf" + sfx]
            tag = f"p{place}: "
            changed = [l for l in difflib.unified_diff(ref, probe, n=0, lineterm="")
                       if l[:1] in "+-" and not l.startswith(("+++", "---"))]
            increments = [l for l in changed if "GL2PrefetchInc" in l]
            others = [l for l in changed if "GL2PrefetchInc" not in l]
            if main_loop(ref) != main_loop(probe):
                problems.append(tag + "probe main loop differs from ref")
            if not increments:
                problems.append(tag + "probe has the same address increment as ref")
            if not PREFETCH.search("\n".join(main_loop(ref))):
                problems.append(tag + "ref has no prefetch in the main loop")
            # nopf: the probe's schedule without its prefetches. Only the kernel entry prologue's
            # prefetch is left (every kernel has it, pgl0 too), and once the prefetches and the lines
            # the post-scheduler passes rewrite are set aside the main loop is the probe's.
            if len(PREFETCH.findall("\n".join(nopf))) != entry:
                problems.append(tag + f"nopf has {len(PREFETCH.findall(chr(10).join(nopf)))} "
                                f"prefetches, pgl0 {entry}")
            loop_probe, loop_nopf = main_loop(probe), main_loop(nopf)
            kept = [l for l in code_lines(loop_probe) if not PREFETCH.match(l)]
            nopf_code = code_lines(loop_nopf)
            if [l for l in kept if l not in CLUSTER_SIGNAL] != [l for l in nopf_code if l not in CLUSTER_SIGNAL]:
                problems.append(tag + "nopf main loop is not the probe's without its prefetches")
            post = {k: (sum(bool(re.match(rf"\s*s_{k}\b", l)) for l in loop_probe),
                        sum(bool(re.match(rf"\s*s_{k}\b", l)) for l in loop_nopf))
                    for k in ("set_vgpr_msb", "wait_alu")}
            same = "" if not place else (", main loop = p0's" if main_loop(ref) == main_loop(texts["ref"])
                                         else ", main loop differs from p0")
            lines.append(f"{tag}{len(increments)} increment lines, {len(others)} other lines off the "
                         f"main loop; prefetch -> tensor_load {placement(main_loop(ref))}{same}; nopf: "
                         + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in post.items())
                         + (", cluster signal moved" if kept != nopf_code else "")
                         + "".join(f"\n        {l}" for l in others))
        bad += bool(problems)
        print(f"{'BAD' if problems else 'OK '} {name}" + "".join(f"\n    {l}" for l in lines)
              + "".join(f"\n    PROBLEM {p}" for p in problems))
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
    """pending (not built), built, done, failed (client exit != 0)."""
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
        print(f"{name:40} {st}")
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
    # SIGINT/SIGTERM go to the client and the wait goes on until it exits. subprocess.run would
    # SIGKILL the client on any exception in the wait, and Python's default SIGTERM would orphan it.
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
        if (run_dir / "exit_code").is_file():  # an earlier launch failed: keep it
            log(f"{name}: earlier launch moved to {move_stale(run_dir).name}")
        inis = sorted((run_dir / "build").glob("1_BenchmarkProblems/*/00_Final/**/ClientParameters.ini"))
        if len(inis) != 1:
            log(f"STOP: {name}: expected one ClientParameters.ini, found {len(inis)}")
            sys.exit(2)
        ini = run_dir / "ClientParameters.ini"
        ini.write_text(patch_ini(inis[0], run_dir / "results.csv"))
        log(f"{name}: client")
        with open(run_dir / "client.log", "w") as fh:
            client_proc = subprocess.Popen([str(client), "--config-file", str(ini)], env=env,
                                           stdout=fh, stderr=subprocess.STDOUT)
            if stop:  # signal between the check above and the launch
                client_proc.send_signal(stop[0])
            rc = client_proc.wait()
            client_proc = None
        if rc < 0:  # stopped by a signal: no exit_code, so the config stays built and runs again
            log(f"STOP: {name}: client stopped by signal {-rc}, outputs moved to "
                f"{move_stale(run_dir).name}")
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
# Each metric is a time ratio - 1 in %, + = the prefetches cost / bring / win that much.
METRICS = {}
for _place in PLACES:
    _s = suffix(_place)
    METRICS.update({
        f"cost{_s}_pct": ("probe" + _s, "pgl0"),          # time the prefetches add
        f"code{_s}_pct": ("nopf" + _s, "pgl0"),           # their address/guard code and schedule
        f"prefetch{_s}_pct": ("probe" + _s, "nopf" + _s), # the instructions and their GL2 requests
        f"benefit{_s}_pct": ("probe" + _s, "ref" + _s),   # time their distance saves
        f"net{_s}_pct": ("pgl0", "ref" + _s)})            # what PrefetchGL2 2 wins over 0
    if _place:
        METRICS[f"gain{_s}_pct"] = ("ref", "ref" + _s)    # + = this placement beats develop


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
    for name in names(a.names):
        per_order = {}
        for suffix in ("", "_rev"):
            if state(out_root / (name + suffix)) != "done":
                continue
            log_path = out_root / (name + suffix) / "client.log"
            by_run = {}
            for r in client_rows(log_path):
                by_run.setdefault(int(r["run"]), {})[label(r["solution"])] = float(r["time-us"])
            order = "rev" if suffix else "fwd"
            for run, t in sorted(by_run.items()):
                if set(t) != set(LABELS):
                    raise SystemExit(f"{log_path}: run {run} has {sorted(t)}")
                pct = {m: (t[x] / t[y] - 1) * 100 for m, (x, y) in METRICS.items()}
                rows.append({"kernel": name, "order": order, "run": run,
                             **{f"{lab}_us": t[lab] for lab in LABELS},
                             **{m: round(v, 3) for m, v in pct.items()}, "used": run >= 1})
                if run >= 1:
                    per_order.setdefault(order, []).append(pct)
        if not per_order:
            continue
        for metric in METRICS:
            both = [p[metric] for v in per_order.values() for p in v]
            med = statistics.median(both)
            same = all(s > 0 for s in both) or all(s < 0 for s in both)
            fr = {k: round(statistics.median(p[metric] for p in v), 3) for k, v in per_order.items()}
            verdict = "difference" if same and abs(med) >= 0.5 else "within noise"
            if len(per_order) < 2:
                verdict += " (one order only)"
            summary.append({"kernel": name, "metric": metric, "fwd_median_pct": fr.get("fwd", ""),
                            "rev_median_pct": fr.get("rev", ""), "median_pct": round(med, 3),
                            "rounds": len(both), "min_pct": round(min(both), 3),
                            "max_pct": round(max(both), 3), "same_sign": same, "verdict": verdict})
    if not summary:
        raise SystemExit(f"no finished config under {out_root}")
    for fname, data in (("rounds.csv", rows), ("summary.csv", summary)):
        with open(out_root / fname, "w", newline="") as fh:
            w = csv.DictWriter(fh, list(data[0]))
            w.writeheader()
            w.writerows(data)
    w = max(len(s["kernel"]) for s in summary)
    for s in summary:
        print(f"{s['kernel']:{w}}  {s['metric']:16}  fwd {s['fwd_median_pct']:>7}  rev {s['rev_median_pct']:>7}  "
              f"median {s['median_pct']:>7}  [{s['min_pct']}, {s['max_pct']}]  {s['verdict']}")
    print(f"-> {out_root / 'summary.csv'}, {out_root / 'rounds.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make")
    p = sub.add_parser("check")
    p.add_argument("names", nargs="*")
    p.add_argument("--out", default="check")
    p = sub.add_parser("build")
    p.add_argument("names", nargs="*")
    p.add_argument("--out", default="results")
    p = sub.add_parser("status")
    p.add_argument("--out", default="results")
    p = sub.add_parser("run")
    p.add_argument("names", nargs="*", help="kernels or configs; none = the next pending config")
    p.add_argument("--out", default="results")
    p.add_argument("--client", default=str(CLIENT))
    p = sub.add_parser("collect")
    p.add_argument("names", nargs="*")
    p.add_argument("--out", default="results")
    a = ap.parse_args()
    {"make": cmd_make, "check": cmd_check, "build": cmd_build, "status": cmd_status, "run": cmd_run,
     "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
