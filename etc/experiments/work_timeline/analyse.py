#!/usr/bin/env python3
"""Where a run's pool threads were idle, from its work timeline (ph.work_mode(timeline=dir), one
rank.<rank>.jsonl per rank): doc/simulator/work_mode.md#timeline

    python3 etc/experiments/work_timeline/analyse.py <dir> [--rank R] [--calls N]

<dir> without rank files: its latest subdirectory by name (harris.py --timeline writes
<run dir>/timeline/<time>, a directory per invocation).

Per rank, level, stage and mode, summed over the calls, in thread seconds (a call's threads times its
time):
    work      the threads over the work (begin to work_end)
    busy      patch tasks running, util = busy / work
    dispatch  idle before the call's last patch started: no patch handed to a free thread yet
    tail      idle after it: the threads with nothing left while the last patches finish
    copy      idle while the copy after ends (work_end to end)
tail patch: the cells of the patches still running at the last start, against the mean patch's."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

COLUMNS = ("calls", "work", "busy", "dispatch", "tail", "copy", "tail_cells", "cells")


def calls_of(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def split(call):
    """a call's thread seconds: work, busy, dispatch idle, tail idle, copy idle, and the cells of
    the tail patches and of all"""
    threads = max(call["threads"], 1)
    begin, work_end, end = call["begin"], call["work_end"], call["end"]
    patches = call["patches"]
    work = threads * (work_end - begin)
    copy = threads * (end - work_end)
    if not patches:
        return work, 0.0, work, 0.0, copy, 0, 0
    last_start = max(p[2] for p in patches)
    busy = sum(p[3] - p[2] for p in patches)
    # per thread: busy after the last start, the rest of that stretch is the tail's idle
    after = defaultdict(float)
    for _, thread, t0, t1, _ in patches:
        after[thread] += max(0.0, t1 - max(t0, last_start))
    tail = threads * (work_end - last_start) - sum(after.values())
    dispatch = work - busy - tail
    tail_cells = sum(p[4] for p in patches if p[3] > last_start)
    return work, busy, dispatch, tail, copy, tail_cells, sum(p[4] for p in patches)


def rank_files_dir(dir):
    """dir's latest subdirectory (by name) with rank files, else dir if it has them (an older
    layout's rank files beside newer runs' subdirectories do not hide them)"""
    dir = Path(dir)
    runs = sorted(d for d in dir.iterdir() if d.is_dir() and any(d.glob("rank.*.jsonl")))
    if runs:
        return runs[-1]
    if any(dir.glob("rank.*.jsonl")):
        return dir
    raise SystemExit(f"{dir}: no rank.*.jsonl files")


def table(dir, rank=None, n_calls=0):
    rows = defaultdict(lambda: dict.fromkeys(COLUMNS, 0))
    sizes = defaultdict(list)
    files = sorted(Path(dir).glob("rank.*.jsonl"), key=lambda p: int(p.suffixes[0][1:]))
    for path in files:
        r = int(path.suffixes[0][1:])
        if rank is not None and r != rank:
            continue
        for k, call in enumerate(calls_of(path)):
            if n_calls and k >= n_calls:
                break
            key = (r, call["ln"], call.get("stage") or "-", call["mode"])
            row = rows[key]
            row["calls"] += 1
            for name, value in zip(COLUMNS[1:], split(call)):
                row[name] += value
            sizes[key] += [p[4] for p in call["patches"]]
    return rows, sizes


def show(rows, sizes):
    print(
        f"{'rank':>4} {'ln':>2} {'stage':20} {'mode':24} {'calls':>6} {'work s':>9} {'util':>5} "
        f"{'dispatch':>8} {'tail':>6} {'copy':>6} {'tail patch':>10}"
    )
    for (r, ln, stage, mode), row in sorted(rows.items()):
        work = row["work"] or 1.0
        mean = sum(sizes[(r, ln, stage, mode)]) / max(
            len(sizes[(r, ln, stage, mode)]), 1
        )
        n_tail = row["tail_cells"] / mean if mean else 0
        busy, dispatch, tail, copy = (
            f"{100 * row[k] / work:.1f}%" for k in ("busy", "dispatch", "tail", "copy")
        )
        print(
            f"{r:>4} {ln:>2} {stage:20} {mode:24} {row['calls']:>6} {row['work']:>9.3f} {busy:>5} "
            f"{dispatch:>8} {tail:>6} {copy:>6} {n_tail / max(row['calls'], 1):>9.2f}x"
        )
    print(
        "(dispatch, tail, copy: idle thread time as a share of the work's; tail patch: the cells"
    )
    print(" still running at the last start a call, in mean patches)")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument(
        "dir", help="the timeline's directory (rank.<rank>.jsonl), or one of them per run"
    )
    p.add_argument("--rank", type=int, default=None, help="one rank only")
    p.add_argument("--calls", type=int, default=0, help="the first N calls a rank only")
    args = p.parse_args()
    dir = rank_files_dir(args.dir)
    print(f"timeline {dir}")
    rows, sizes = table(dir, args.rank, args.calls)
    if not rows:
        of = f" of rank {args.rank}" if args.rank is not None else ""
        raise SystemExit(f"{dir}: no calls{of}")
    show(rows, sizes)


if __name__ == "__main__":
    main()
