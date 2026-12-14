#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Cost and benefit of the gfx1250 GL2 prefetches on the medium perf kernels.

Each kernel config builds one medium perf kernel five ways in one Tensile client run (one
ForkParameters group):
  ref    PrefetchGL2 2 (the perf YAML)               = base + code + prefetch - benefit
  probe  PrefetchGL2 2, Gl2PrefetchProbe 1           = base + code + prefetch
  nopf   probe, RemoveScheduledInstructions
         global_prefetch_b8                          = base + code
  line   PrefetchGL2 2, Gl2PrefetchProbe 2           = base + code + prefetch instructions with
                                                     one GL2 line each
  pgl0   PrefetchGL2 0, Gl2PrefetchProbe 0           = base
The probe keeps every prefetch instruction and its schedule but sets the address increment to 0:
every prefetch fetches the lines of the first one again (GL2 hits), so it brings no tile ahead.
nopf is the probe with its global_prefetch_b8 instructions taken out after scheduling (StinkyTofu
RemoveScheduledInstructions): the same schedule with the address and guard code but no prefetch
instruction and no GL2 request. code = the address/guard code and the schedule it changes;
prefetch = the prefetch instructions themselves and their GL2 requests.
line is the probe with every thread of a workgroup on the same chunk: the main loop is the probe's,
but each prefetch instruction requests one line instead of one per lane. prefetch - line_prefetch
is then the part of the prefetch cost that grows with the GL2 requests, line_prefetch the part
that comes with the instructions.
Gl2PrefetchProbe 0 changes nothing; it only tags the pgl0 kernel name (_STP_Gl2PrefetchProbe0).
ref, probe, nopf and line are built for each prefetch placement (StinkyTofu SingleStagePrefetchPlace,
experiment): 0 = develop (labels ref, probe, nopf); 1 = the prefetch group pinned to the stage
barrier the ds_loads end at, right in front of its tensor_load (ref_p1, probe_p1, nopf_p1, line_p1);
2 = as 1, and each prefetch after its tensor_load (ref_p2, probe_p2, nopf_p2, line_p2). If the prefetches delay the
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
  pmc     KERNEL...      GL2 counters of every kernel of the built fwd config, one rocprofv3 run
                         per KERNEL (one client process per counter pass; two passes by default)
  att     KERNEL LABEL...  thread trace (ATT) of one dispatch per LABEL, one rocprofv3 run per LABEL,
                         then att_loop.py over every traced LABEL of KERNEL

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
import shutil
import signal
import sqlite3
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
         "nopf": {"Gl2PrefetchProbe": 1, "RemoveScheduledInstructions": "global_prefetch_b8"},
         "line": {"Gl2PrefetchProbe": 2}}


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
            else "probe" if "Gl2PrefetchProbe1" in items
            else "line" if "Gl2PrefetchProbe2" in items else "ref")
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
            line = texts["line" + sfx]
            if main_loop(line) != main_loop(probe):
                problems.append(tag + "line main loop differs from probe")
            if not [l for l in line if "one-line probe" in l]:
                problems.append(tag + "line has no one-line start address")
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


def patch_ini(src, results, extra=None):
    over = dict(extra or {}, **{"results-file": str(results), "device-idx": "0"})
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


def client_env(client):
    env = dict(os.environ, HSA_HOTSWAP_DISABLE="1")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(p for p in (str(client.parent.parent),
                                                         os.environ.get("LD_LIBRARY_PATH", "")) if p)
    return env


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
    env = client_env(client)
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
        f"line_prefetch{_s}_pct": ("line" + _s, "nopf" + _s),  # the instructions, one line each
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


def rocprofv3():
    path = os.pathsep.join(p for p in (os.path.join(os.environ.get("ROCM_PATH", ""), "bin"),
                                       os.environ.get("PATH", "")) if p)
    found = shutil.which("rocprofv3", path=path)
    if not found:
        raise SystemExit("rocprofv3 not found (ROCM_PATH/bin, PATH)")
    return found


def kernel_names(results, kernel):
    """{label: kernel name} of the kernels of KERNEL's built fwd config (KernelNameMin, which is
    the code object symbol)."""
    files = sorted((results / kernel / "build").glob("1_BenchmarkProblems/*/Data/*.yaml"))
    found = {}
    for f in files:
        for name in re.findall(r"KernelNameMin: (Cijk_\S+)", f.read_text()):
            found.setdefault(label(name), set()).add(name)
    if sorted(found) != sorted(LABELS) or any(len(v) != 1 for v in found.values()):
        raise SystemExit(f"{kernel}: expected one kernel per label in {results / kernel / 'build'}, "
                         f"found { {k: len(v) for k, v in found.items()} } (build it first)")
    return {lab: v.pop() for lab, v in found.items()}


def build_ini(results, kernel):
    inis = sorted((results / kernel / "build").glob("1_BenchmarkProblems/*/00_Final/**/ClientParameters.ini"))
    if len(inis) != 1:
        raise SystemExit(f"{kernel}: expected one ClientParameters.ini in the build, found {len(inis)}")
    return inis[0]


def profile(cmd, env, run_dir, ini, stamp):
    """Run one rocprofv3 command in run_dir unless it already exited 0 with the same stamp.
    Returns True when it ran. Stops on any non-zero exit; nothing is retried or killed."""
    done = (run_dir / "exit_code").is_file() and (run_dir / "exit_code").read_text().strip() == "0"
    if done and (run_dir / "stamp.txt").is_file() and (run_dir / "stamp.txt").read_text() == stamp:
        log(f"{run_dir}: done, skipped")
        return False
    if run_dir.exists():
        raise SystemExit(f"{run_dir} holds an unfinished or different run: move it away first")
    run_dir.mkdir(parents=True)
    (run_dir / "ClientParameters.ini").write_text(ini)
    (run_dir / "stamp.txt").write_text(stamp)
    (run_dir / "command.txt").write_text(" ".join(cmd) + "\n")
    with open(run_dir / "client.log", "w") as fh:
        rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    (run_dir / "exit_code").write_text(f"{rc}\n")
    if rc != 0:
        log(f"STOP: rocprofv3 exit {rc}, see {run_dir / 'client.log'}. Report; do not retry.")
        sys.exit(1)
    return True


# Two GL2 counter passes: memory reads, their in-flight level (mean latency) and the GL2 hit rate;
# then the GL2 request-side stalls. GRBM_GUI_ACTIVE in each pass for the GPU-busy cycles.
PMC_GROUPS = ["GRBM_GUI_ACTIVE GL2C_EA_RDREQ GL2C_EA_RDREQ_LEVEL GL2C_HIT GL2C_MISS",
              "GRBM_GUI_ACTIVE GL2C_REQ GL2C_TAG_STALL GL2C_LATENCY_FIFO_FULL GL2C_IB_STALL"]
# The client settings of a profiled run: each kernel dispatches 25 times, the first 10 are dropped.
PROFILE_INI = {"num-warmups": "20", "num-enqueues-per-sync": "5", "num-benchmarks": "1"}
PMC_SKIP = 10


def read_counters(run_dir):
    """{(file, dispatch id): (kernel name, {counter: value summed over instances})}."""
    files = sorted(run_dir.rglob("*counter_collection.csv"))
    if not files:
        raise SystemExit(f"{run_dir}: no *counter_collection.csv")
    out = {}
    for f in files:
        with open(f, newline="") as fh:
            rows = csv.reader(fh)
            header = [h.lower() for h in next(rows)]
            di, kn = header.index("dispatch_id"), header.index("kernel_name")
            cn, cv = header.index("counter_name"), header.index("counter_value")
            for r in rows:
                # Dispatch ids restart in each pass's process: key them by file as well.
                _, counters = out.setdefault((f, int(r[di])), (r[kn], {}))
                counters[r[cn]] = counters.get(r[cn], 0.0) + float(r[cv])
    return out


def cmd_pmc(a):
    results, out_root = pathlib.Path(a.results).resolve(), pathlib.Path(a.out).resolve()
    client = pathlib.Path(a.client).resolve()
    env, prof, groups = client_env(client), rocprofv3(), a.pmc or PMC_GROUPS
    for kernel in names(a.names):
        kernel_names(results, kernel)  # the build is there and every label has its kernel
        run_dir = out_root / kernel
        ini = patch_ini(build_ini(results, kernel), run_dir / "results.csv", PROFILE_INI)
        cmd = [prof, "--kernel-include-regex", "^Cijk_", "-d", str(run_dir), "-f", "csv"]
        for g in groups:
            cmd += ["--pmc", g]
        cmd += ["--", str(client), "--config-file", str(run_dir / "ClientParameters.ini")]
        log(f"{kernel}: {len(groups)} counter pass(es)")
        profile(cmd, env, run_dir, ini, ini + "groups: " + " | ".join(groups) + "\n")
        per_label = {}
        for (f, _), (name, counters) in sorted(read_counters(run_dir).items(),
                                                key=lambda x: (str(x[0][0]), x[0][1])):
            name = name.split("(")[0].strip().removesuffix(".kd")
            if name.startswith("Cijk_"):
                per_label.setdefault((label(name), f), []).append(counters)
        merged = {}
        for (lab, _), seq in per_label.items():
            merged.setdefault(lab, []).extend(seq[PMC_SKIP:])
        rows = []
        for lab in LABELS:
            seq = merged.get(lab, [])
            med = {c: statistics.median([d[c] for d in seq if c in d])
                   for c in sorted({c for d in seq for c in d})}
            if med.get("GL2C_EA_RDREQ") and "GL2C_EA_RDREQ_LEVEL" in med:
                med["EA_READ_LATENCY"] = med["GL2C_EA_RDREQ_LEVEL"] / med["GL2C_EA_RDREQ"]
            if med.get("GL2C_HIT", 0) + med.get("GL2C_MISS", 0) > 0:
                med["GL2_HIT_RATE"] = med["GL2C_HIT"] / (med["GL2C_HIT"] + med["GL2C_MISS"])
            rows += [{"kernel": kernel, "label": lab, "counter": c, "median_per_dispatch": v,
                      "dispatches": len(seq)} for c, v in med.items()]
        if not rows:
            raise SystemExit(f"{kernel}: no Cijk_ dispatch with counters")
        with open(run_dir / "pmc.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        counters = sorted({r["counter"] for r in rows})
        table = {(r["label"], r["counter"]): r["median_per_dispatch"] for r in rows}
        print(f"{kernel} (median per dispatch, {PMC_SKIP} dispatches dropped)\n"
              f"{'label':10}" + "".join(f"{c[:22]:>24}" for c in counters))
        for lab in LABELS:
            print(f"{lab:10}" + "".join(f"{table.get((lab, c), float('nan')):24.4g}" for c in counters))
        log(f"-> {run_dir / 'pmc.csv'}")


def find_decoder(given):
    """The directory of librocprof-trace-decoder.so: --decoder, $PF_ATT_DECODER, or ~/trace-decoder."""
    if given:
        return pathlib.Path(given)
    if os.environ.get("PF_ATT_DECODER"):
        return pathlib.Path(os.environ["PF_ATT_DECODER"])
    root = pathlib.Path.home() / "trace-decoder"
    libs = sorted(root.glob("build/lib/librocprof-trace-decoder.so")) or \
        sorted(root.rglob("librocprof-trace-decoder.so"))
    return libs[0].parent if libs else None


def traced(run_dir):
    """[(ui_output dir, kernel name)] of the dispatches one ATT run traced."""
    uis = sorted(run_dir.glob("ui_output_*"))
    dbs = sorted(run_dir.glob("*/*_results.db"))
    if not uis or len(dbs) != 1:
        raise SystemExit(f"{run_dir}: {len(uis)} ui_output_* dirs, {len(dbs)} results.db (decoder loaded?)")
    out = []
    with sqlite3.connect(dbs[0]) as db:
        for ui in uis:
            if not list(ui.glob("se*_wv*.json")):
                raise SystemExit(f"{ui}: no traced wave")
            dispatch = int(ui.name.rsplit("_", 1)[1])
            rows = [r[0] for r in db.execute("select name from kernels where dispatch_id = ?", (dispatch,))]
            if len(rows) != 1:
                raise SystemExit(f"{dbs[0]}: {len(rows)} kernel records for dispatch {dispatch}")
            out.append((ui, rows[0].split("(")[0].strip().removesuffix(".kd")))
    return out


def cmd_att(a):
    results, out_root = pathlib.Path(a.results).resolve(), pathlib.Path(a.out).resolve()
    client = pathlib.Path(a.client).resolve()
    if a.kernel not in KERNELS:
        raise SystemExit(f"unknown kernel {a.kernel}: {KERNELS}")
    want = kernel_names(results, a.kernel)
    unknown = [lab for lab in a.labels if lab not in want]
    if unknown:
        raise SystemExit(f"unknown labels {unknown}: {LABELS}")
    decoder = find_decoder(a.decoder)
    if not decoder or not list(decoder.glob("librocprof-trace-decoder.so*")):
        raise SystemExit("no rocprof-trace-decoder (rocm-systems develop, which has the gfx1250 "
                         "prefetch fix of PR 11773): give --decoder DIR or set PF_ATT_DECODER")
    env, prof = client_env(client), rocprofv3()
    settings = dict(PROFILE_INI, **{"num-warmups": str(max(20, a.iteration + 5))})
    kdir = out_root / a.kernel
    # One client process per label: --kernel-iteration-range counts the dispatches of every
    # matched kernel together, so one run cannot trace the same dispatch of several kernels.
    for lab in a.labels:
        run_dir = kdir / lab
        ini = patch_ini(build_ini(results, a.kernel), run_dir / "results.csv", settings)
        cmd = [prof, "--att", "--kernel-trace", "--kernel-include-regex", f"^{want[lab]}(\\.kd)?$",
               "--kernel-iteration-range", f"[{a.iteration}]", "--att-library-path", str(decoder),
               "-d", str(run_dir)]
        for flag, val in (("--att-target-cu", a.target_cu), ("--att-simd-select", a.simd_select),
                          ("--att-shader-engine-mask", a.se_mask)):
            if val is not None:
                cmd += [flag, str(val)]
        cmd += ["--", str(client), "--config-file", str(run_dir / "ClientParameters.ini")]
        log(f"{a.kernel}/{lab}: tracing dispatch {a.iteration}")
        if profile(cmd, env, run_dir, ini, ini + " ".join(cmd[1:-3]) + "\n"):
            got = traced(run_dir)
            if [name for _, name in got] != [want[lab]]:
                (run_dir / "exit_code").write_text("check\n")
                raise SystemExit(f"STOP: {run_dir}: traced {[n[-40:] for _, n in got]}, expected one "
                                 f"dispatch of {lab}")
            log(f"{a.kernel}/{lab}: {got[0][0].name}, {len(list(got[0][0].glob('se*_wv*.json')))} wave(s)")
    done = []
    for run_dir in sorted(p for p in kdir.iterdir() if (p / "exit_code").is_file()):
        if run_dir.name in LABELS and (run_dir / "exit_code").read_text().strip() == "0":
            done.append(f"{run_dir.name}={traced(run_dir)[0][0]}")
    done.sort(key=lambda s: LABELS.index(s.split("=")[0]))
    res = subprocess.run([sys.executable, str(HERE / "att_loop.py"), *done, "--csv-dir", str(kdir)],
                         capture_output=True, text=True)
    (kdir / "att_loop.txt").write_text(res.stdout + res.stderr)
    print(res.stdout + res.stderr, end="")
    if res.returncode:
        sys.exit(res.returncode)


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
    p = sub.add_parser("pmc")
    p.add_argument("names", nargs="+", help="kernels")
    p.add_argument("--results", default="results", help="where build put the configs")
    p.add_argument("--out", default="pmc")
    p.add_argument("--client", default=str(CLIENT))
    p.add_argument("--pmc", action="append", help="one counter pass (space-separated); repeatable")
    p = sub.add_parser("att")
    p.add_argument("kernel")
    p.add_argument("labels", nargs="+")
    p.add_argument("--results", default="results", help="where build put the configs")
    p.add_argument("--out", default="att")
    p.add_argument("--client", default=str(CLIENT))
    p.add_argument("--decoder", help="directory of librocprof-trace-decoder.so")
    p.add_argument("--iteration", type=int, default=15, help="traced dispatch, 0-based")
    p.add_argument("--target-cu", type=int)
    p.add_argument("--simd-select")
    p.add_argument("--se-mask")
    a = ap.parse_args()
    {"make": cmd_make, "check": cmd_check, "build": cmd_build, "status": cmd_status, "run": cmd_run,
     "collect": cmd_collect, "pmc": cmd_pmc, "att": cmd_att}[a.cmd](a)


if __name__ == "__main__":
    main()
