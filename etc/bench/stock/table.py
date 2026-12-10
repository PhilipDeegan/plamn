#!/usr/bin/env python3
"""A set of runs (permutor.py's <out>/<date>/) as a markdown section of the results log
(doc/etc/bench/stock/results.md): its provenance, then a row per run.

  PYTHONPATH=<phlop> python3 etc/bench/stock/table.py .plamn_bench/<date> [--title "..."]

Per run: init (setup + initialization) and the coarse steps' mean, from its log; peak memory
(rank 0's process and descendants, phlop's stats: none if the run ended before the first
sample); the bytes rank 0's main thread read and wrote within the outermost scopes (the scope
timers' io: the diagnostics, the inputs), from its timers; and the scope whose time its child
scopes explain least (its time less theirs, summed over its calls): where a scope is missing.
"""

import argparse
import json
import re
from pathlib import Path


def log_times(run):
    text = (run / "run.log").read_text(errors="replace") if (run / "run.log").exists() else ""
    # every rank prints its own: the slowest's
    init = [float(v) for v in re.findall(r"^init: ([0-9.]+) s", text, re.M)]
    mean = [float(v) for v in re.findall(r"^steps: [0-9.]+ s, mean ([0-9.]+) s", text, re.M)]
    return (max(init) if init else None, max(mean) if mean else None)


def peak_mem_mb(run):
    """max of mem_used_mb over rank 0's snapshots"""
    path = run / ".phare" / "stats" / "rank.0.yaml"
    if not path.exists():
        return None
    headers, peak, in_headers = [], None, False
    for line in path.read_text().splitlines():
        if line.startswith("headers:"):
            in_headers = True
        elif in_headers and line.startswith("- "):
            headers.append(line[2:].strip())
        elif line.startswith("- v: ") and "mem_used_mb" in headers:
            value = line[5:].split(",")[headers.index("mem_used_mb")]
            if value:
                peak = max(peak or 0.0, float(value))
        elif not line.startswith("- "):
            in_headers = False
    return peak


def io_bytes(run):
    """(read, written): rchar and wchar summed over rank 0's outermost scopes"""
    path = run / ".phare" / "timings" / "rank.0.txt"
    if not path.exists():
        return None, None
    read = written = 0
    seen = False
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[0] == "0" and fields[3].startswith("io:"):
            counts = [int(v) for v in fields[3][3:].split(",")]
            read, written, seen = read + counts[0], written + counts[1], True
    return (read, written) if seen else (None, None)


def unscoped(run):
    """(scope, seconds): the scope with the most time its children do not cover, rank 0"""
    from phlop.timing.scope_timer import file_parser

    path = run / ".phare" / "timings" / "rank.0.txt"
    if not path.exists():
        return None
    timers = file_parser(str(path))
    gaps = {}

    def walk(node):
        # children on pool threads may overlap: a scope's own time is at least 0
        own = max(0, node.t - sum(child.t for child in node.c))
        key = timers(node.k)
        gaps[key] = gaps.get(key, 0) + own
        for child in node.c:
            walk(child)

    for root in timers.roots:
        walk(root)
    if not gaps:
        return None
    key = max(gaps, key=gaps.get)
    return key, gaps[key] / 1e9


DIAGS = {"B": "EM_B.vtkhdf", "E": "EM_E.vtkhdf", "n": "ions_pop_protons_density.vtkhdf"}


def level_rms(path):
    """{(level, component): rms over the level's points}: order and patch cut free"""
    import h5py
    import numpy as np

    out = {}
    with h5py.File(path) as f:
        for name, level in f["VTKHDF"].items():
            if not name.startswith("Level"):
                continue
            data = np.asarray(level["PointData"]["data"], dtype=float)
            data = data.reshape(len(data), -1)
            for c in range(data.shape[1]):
                out[(name, c)] = float(np.sqrt(np.mean(data[:, c] ** 2)))
    return out


def consistency(run, ref):
    """per quantity, the largest relative rms difference from ref over levels and components"""
    if ref is None:
        return None
    worst = {}
    for q, name in DIAGS.items():
        a, b = run / ".phare" / "diags" / name, ref / ".phare" / "diags" / name
        if not (a.exists() and b.exists()):
            return None
        ra, rb = level_rms(a), level_rms(b)
        if ra.keys() != rb.keys():
            worst[q] = float("inf")  # levels missing on one side
            continue
        scale = max(rb.values()) or 1.0
        worst[q] = max(abs(ra[k] - rb[k]) / max(rb[k], 1e-3 * scale) for k in rb)
    return worst


def fmt(value, spec):
    return "-" if value is None else format(value, spec)


def mib(value):
    return "-" if value is None else f"{value / 2**20:.1f}"


def section(out_dir, title=None, levels=None):
    meta = json.loads((out_dir / "meta.json").read_text())
    repos = ", ".join(
        f"{name} {r['commit']} ({r['branch']}{', dirty' if r['dirty'] else ''})"
        for name, r in meta["repos"].items())
    date = meta["date"]
    lines = [f"## {date[:4]}-{date[4:6]}-{date[6:8]}{f': {title}' if title else ''}", "",
             f"{repos}; {meta['cpu']}; run `{out_dir.name}`.", ""]
    head = ["ndim", "levels", "patch", "layout", "alloc", "ranks:pools:threads", "exit", "init s",
            "step s (mean)", "wall s", "peak MiB", "read MiB", "written MiB",
            "most unscoped (s)", "rms vs PHARE (B E n)"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    rows = []
    runs = sorted(p for p in out_dir.iterdir() if (p / "record.json").exists())
    records = {run: json.loads((run / "record.json").read_text()) for run in runs}
    case = lambda r: (r["ndim"], r["max_nbr_levels"], r.get("patch"), r["steps"], r["ppc"])
    refs = {case(r): run for run, r in records.items()
            if r["model_layout"] == "PHARE" and r["exit_code"] == 0}
    for run in runs:
        r = json.loads((run / "record.json").read_text())
        if levels and r["max_nbr_levels"] not in levels:
            continue
        init, mean = log_times(run)
        peak = peak_mem_mb(run)
        read, written = io_bytes(run)
        gap = unscoped(run)
        diff = consistency(run, refs.get(case(r))) if r["model_layout"] != "PHARE" else None
        rows.append(((r["ndim"], r["max_nbr_levels"], r["allocator"], r["model_layout"]), [
            str(r["ndim"]), str(r["max_nbr_levels"]), str(r.get("patch") or "level"),
            r["model_layout"], r["allocator"],
            f"{r['mpirun']}:{r['pools']}:{r['threads']}", str(r["exit_code"]),
            fmt(init, ".3f"), fmt(mean, ".4f"), fmt(r["wall_s"], ".1f"), fmt(peak, ".0f"),
            mib(read), mib(written), "-" if gap is None else f"`{gap[0]}` {gap[1]:.2f}",
            "-" if diff is None else " ".join(f"{diff[q]:.1e}" for q in DIAGS)]))
    lines += ["| " + " | ".join(row) + " |" for _, row in sorted(rows)]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--title")
    parser.add_argument("--levels", type=int, nargs="+", help="only these max_nbr_levels")
    args = parser.parse_args()
    print(section(args.out_dir, args.title, args.levels))
