#!/usr/bin/env python3
"""What the thread driving a step did, and how busy the workers were meanwhile, from a work
timeline's phases (ph.work_mode(timeline=dir): doc/simulator/work_mode.md#timeline)

    python3 etc/experiments/work_timeline/critical.py <dir> [--rank R] [--top N] [--skip S]

--skip S: from the end of level 0's S-th step (after_step) on, the first steps' plans and
first regrids left out

Per level, kind (stage, copy, transfer, level, submit) and name, summed over the calls:
    incl      seconds from the phase's begin to its end
    excl      without the phases inside it (a stage's transfers, a step's stages)
    workers   the workers' patch tasks and fanned out tasks (damn fan_out: copies, level
              field ops, ...) running during the exclusive time, as a share of the timeline's
              threads over it: low, the workers waited on this thread
    main cpu  the driving thread on CPU over the phase (inclusive): low, it waited (on the
              workers or on messages)
The total line: the run's span of phases, the driving thread's exclusive time in them, the
workers' share over the span."""

import argparse
import bisect
import json
from collections import defaultdict
from pathlib import Path


def lines_of(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def rank_file(directory, rank):
    d = Path(directory)
    if not (d / f"rank.{rank}.jsonl").exists():
        d = sorted(p for p in d.iterdir() if p.is_dir())[-1]
    return d / f"rank.{rank}.jsonl"


def busy(starts, spans, longest, a, b):
    """the spans' time inside [a, b], spans sorted by start"""
    total = 0.0
    for i in range(bisect.bisect_left(starts, a - longest), len(spans)):
        t0, t1 = spans[i]
        if t0 >= b:
            break
        total += max(0.0, min(t1, b) - max(t0, a))
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dir")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--top", type=int, default=40)
    parser.add_argument(
        "--skip", type=int, default=0, help="level 0 steps left out first"
    )
    args = parser.parse_args()

    phases, spans, threads = [], [], 1
    for rec in lines_of(rank_file(args.dir, args.rank)):
        if "phase" in rec:
            phases.append(rec)
        else:
            threads = max(threads, rec["threads"])
            spans += [(p[2], p[3]) for p in rec["patches"]]
    if not phases:
        raise SystemExit("no phases: a timeline from before they were recorded")
    if args.skip:
        ends = sorted(
            p["end"] for p in phases if p["ln"] == 0 and p["phase"] == "after_step"
        )
        if len(ends) <= args.skip:
            raise SystemExit(f"--skip {args.skip}: only {len(ends)} level 0 steps")
        since = ends[args.skip - 1]
        phases = [p for p in phases if p["begin"] >= since]
        spans = [s for s in spans if s[0] >= since]
    spans.sort()
    starts = [s[0] for s in spans]
    longest = max((t1 - t0 for t0, t1 in spans), default=0.0)

    # exclusive intervals: a phase's span minus its direct children's (phases nest, one thread)
    phases.sort(key=lambda p: (p["begin"], -p["end"]))
    children = defaultdict(list)
    open_ = []
    for i, p in enumerate(phases):
        while open_ and phases[open_[-1]]["end"] <= p["begin"]:
            open_.pop()
        if open_:
            children[open_[-1]].append(i)
        open_.append(i)

    rows = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])
    total_excl = total_busy = 0.0
    for i, p in enumerate(phases):
        gaps, at = [], p["begin"]
        for c in children[i]:
            gaps.append((at, phases[c]["begin"]))
            at = phases[c]["end"]
        gaps.append((at, p["end"]))
        excl = sum(max(0.0, b - a) for a, b in gaps)
        work = sum(busy(starts, spans, longest, a, b) for a, b in gaps if b > a)
        # its fanned out tasks' time (damn fan_out), its children's not
        work += p.get("fan_out", 0.0) - sum(
            phases[c].get("fan_out", 0.0) for c in children[i]
        )
        row = rows[(p["ln"], p["kind"], p["phase"])]
        row[0] += 1
        row[1] += p["end"] - p["begin"]
        row[2] += excl
        row[3] += work
        row[4] += p.get("cpu", -1.0)
        total_excl += excl
        total_busy += work

    span = max(p["end"] for p in phases) - min(p["begin"] for p in phases)
    print(f"timeline {args.dir} rank {args.rank}, {threads} worker threads")
    print(
        f"{'ln':>3} {'kind':9} {'name':22} {'calls':>6} {'incl s':>8} {'excl s':>8} {'workers':>8}"
        f" {'main cpu':>9}"
    )
    for (ln, kind, name), (calls, incl, excl, work, cpu) in sorted(
        rows.items(), key=lambda kv: -kv[1][2]
    )[: args.top]:
        share = work / (threads * excl) if excl else 0.0
        main = f"{100 * cpu / incl:8.1f}%" if cpu >= 0 and incl else f"{'-':>9}"
        print(
            f"{ln:>3} {kind:9} {name:22} {calls:>6} {incl:8.3f} {excl:8.3f} {100 * share:7.1f}%"
            f" {main}"
        )
    all_busy = busy(starts, spans, longest, -1e30, 1e30)
    print(
        f"total: span {span:.3f} s, the driving thread's phases {total_excl:.3f} s exclusive, "
        f"workers {100 * all_busy / (threads * span):.1f}% busy over the span"
    )


if __name__ == "__main__":
    main()
