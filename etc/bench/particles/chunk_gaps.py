#!/usr/bin/env python3
"""SoAChunked's gaps (mutators/chunked/soa.hpp) against a sort on every change of cell:
harris 2D or 3D (the comparison ladder's, etc/compare/phare/cases.py: tagging, 3 levels), no
diagnostics, one process (one rank, one thread) per run, each over-allocation fraction in turn
(ph.tuning(over_alloc=): the gaps, a fraction of the border cells' particles; 0: no gaps, the
post push sync and the exchange sort each time), repeated. --vbulk: the protons drift along x
(about along B: little v x B), every particle's cell changing the same way

  PYTHONPATH=.:<pyphare> python3 etc/bench/particles/chunk_gaps.py \\
      [--case harris_2d|harris_3d] [--vbulk 0] [--steps 20] [--ppc 100] \\
      [--slacks 0,.05,.1,.2] [--repeat 2]

Per run: the steps' wall time and, from the scope timers (PLAMN_SCOPE_TIMING=1), the time of
the scopes the gaps change: the post push sync (resettle, or the sync then a sort), the
exchange's arrivals (copy) and SoAChunked's sorts (and their number). Needs the SoAChunked
module of the dimension (./mkn.py --dim 2 --layout SoAChunked).
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# the scopes reported (substrings of their keys), their times summed over the run
SCOPES = {
    "sync": "FlatParallelParticlesSynchronisedMover::post_move_sync",
    "on_moved": "FlatParallelParticlesSynchronisedMover::on_moved",
    "resettle": "SoAChunked::resettle",
    "sort": "SoAChunked::sort",
}


def child(case, vbulk, steps, ppc, slack):
    os.environ["LADDER_PPC"] = str(ppc)
    sys.path.insert(0, str(ROOT / "etc" / "compare" / "phare"))
    import cases

    cases.PPC = ppc
    cases._diagnostics = lambda *args, **kwargs: None  # timing the steps, not the dumps

    import plamn

    plamn.patch()
    import pyphare.pharein as ph
    from pyphare.simulator.simulator import Simulator, startMPI

    from plamn.tuning import tuning

    if vbulk:
        model = ph.MaxwellianFluidModel

        def drifting(**kwargs):
            kwargs["protons"]["vbulkx"] = lambda *xyz: 0.0 * xyz[0] + vbulk
            return model(**kwargs)

        ph.MaxwellianFluidModel = drifting

    startMPI()
    cases.CASES[case]["steps"] = steps
    sim = cases.simulation(case, out=os.getcwd())
    sim.model_layout = "SoAChunked"
    sim.tuning = tuning(over_alloc=slack)
    simulator = Simulator(sim, log_to_file=False).setup().initialize()
    start = time.perf_counter()
    for _ in range(steps):
        simulator.advance()
    seconds = time.perf_counter() - start
    levels = simulator.cpp_sim.n_levels()
    particles = sum(simulator.cpp_sim.particle_count(ln) for ln in range(levels))
    simulator.reset()  # writes the scope timers
    print(f"RESULT {seconds} {levels} {particles}")


def scope_times(path):
    """{scope: seconds} summed over every call, from a phlop scope timer file (ns)."""
    from phlop.timing import scope_timer

    lines = [line for line in Path(path).read_text().splitlines(True) if not line.startswith("#")]
    timers = scope_timer.lines_parser(lines)  # without damn's '#clock' header
    totals = dict.fromkeys(SCOPES, 0.0)
    totals["sorts"] = 0
    stack = list(timers.roots)
    while stack:
        node = stack.pop()
        stack.extend(node.c)
        key = timers(node.k)
        for name, scope in SCOPES.items():
            if key.endswith(scope):
                totals[name] += node.t / 1e9
                totals["sorts"] += name == "sort"
    return totals


def run(slack, args):
    with tempfile.TemporaryDirectory() as tmp:
        paths = [str(Path(p).resolve()) for p in os.environ.get("PYTHONPATH", "").split(":") if p]
        env = dict(os.environ, PLAMN_SCOPE_TIMING="1",
                   PYTHONPATH=":".join([str(ROOT)] + paths))  # run in tmp
        out = subprocess.run(
            [sys.executable, __file__, "--child", "--case", args.case, "--vbulk",
             str(args.vbulk), "--steps", str(args.steps), "--ppc", str(args.ppc),
             "--slack", str(slack)],
            cwd=tmp, env=env, capture_output=True, text=True, check=False,
        )
        if out.returncode:
            sys.exit(out.stdout[-3000:] + out.stderr[-3000:])
        line = next(ln for ln in out.stdout.splitlines() if ln.startswith("RESULT"))
        seconds, levels, particles = line.split()[1:]
        timings = Path(tmp) / ".phare" / "timings" / "rank.0.txt"
        scopes = scope_times(timings) if timings.exists() else {}
        return float(seconds), int(levels), int(particles), scopes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="harris_2d", choices=["harris_2d", "harris_3d"])
    parser.add_argument("--vbulk", type=float, default=0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--ppc", type=int, default=100)
    parser.add_argument("--slacks", default="0,.05,.1,.2")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--slack", type=float, default=0)  # the child's
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.child:
        return child(args.case, args.vbulk, args.steps, args.ppc, args.slack)

    print(f"{args.case}, vbulk x {args.vbulk}, {args.ppc} ppc, {args.steps} steps, 1 rank, 1 thread")
    print(f"{'slack':>6} {'steps s':>8} {'levels':>6} {'particles':>10} "
          + " ".join(f"{name:>9}" for name in SCOPES) + f" {'sorts':>6}")
    for _ in range(args.repeat):
        for slack in [float(s) for s in args.slacks.split(",")]:
            seconds, levels, particles, scopes = run(slack, args)
            print(f"{slack:>6} {seconds:>8.2f} {levels:>6} {particles:>10} "
                  + " ".join(f"{scopes.get(name, float('nan')):>9.3f}" for name in SCOPES)
                  + f" {scopes.get('sorts', 0):>6}", flush=True)


if __name__ == "__main__":
    main()
