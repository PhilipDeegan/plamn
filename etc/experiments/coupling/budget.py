"""The MHD -> hybrid boundary's conservation budget (#238): a plasma drifting along x through a
hybrid level over part of a periodic MHD level, uniform or with a density bump in pressure
balance (--bump: its amplitude, at --x0, width --width): a contact the hybrid ions' thermal
streaming smears, MHD keeps, so the models differ where it crosses the boundary. Over the
composite hierarchy (each level's cells the next does not cover) mass, momentum and energy are
constant without the boundary: their drift is what the feedback leaves (or adds). Prints the totals' relative drift
every --every steps; --coupling k=v per piece of ph.coupling (mode=<feedback>, plamn/coupling.py).

needs py_etc and the 1D coupled module built (./mkn.py --dim 1, ./mkn.py --coupled --dim 1);
from the plamn root:
    PYTHONPATH=.:$PHARE/pyphare python3 -u etc/experiments/coupling/budget.py --vx 0.5
"""

import argparse

import numpy as np

NAMES = ("mass", "mx", "my", "mz", "energy")


def const(v):
    return lambda x: v + 0.0 * x


def run(args):
    # P = 1 everywhere, Pi = P - Te n: the bump's peak must leave the ions a pressure (the
    #  spawns clamp Pi at 0, and the models would start apart)
    if args.te * (1.0 + max(args.bump, 0.0)) >= 1.0:
        raise ValueError(f"--te {args.te} --bump {args.bump}: Te n >= P = 1 at the bump's peak")

    import plamn.backend.phare as ph

    ph.global_vars.sim = None
    ph.clearDict()
    ph.Simulation(
        time_step=args.dt,
        time_step_nbr=args.steps,
        cells=(args.cells,),
        dl=(args.dx,),
        largest_patch_size=32,
        refinement_boxes={"L0": {"B0": [(args.lower,), (args.upper,)]}},
        hyper_resistivity=0.0,
        resistivity=0.0,
        eta=0.0,
        nu=0.0,
        gamma=5.0 / 3.0,
        hall=False,
        max_mhd_level=1,
        reconstruction="Linear",
        limiter="VanLeer",
        riemann="Rusanov",
        mhd_timestepper="TVDRK2",
        model_options=["MHDModel", "HybridModel"],
        coupling=dict(kv.split("=", 1) for kv in args.coupling),
    )
    species = {"charge": 1, "mass": 1, "nbr_part_per_cell": args.ppc, "init": {"seed": args.seed}}

    def density(x):
        return 1.0 + args.bump * np.exp(-(((x - args.x0) / args.width) ** 2))

    ph.MHDModel(
        density=density, vx=const(args.vx), vy=const(0.0), vz=const(0.0),
        bx=const(1.0), by=const(0.0), bz=const(0.0), p=const(1.0),
        protons=species,
    )
    ph.ElectronModel(closure="isothermal", Te=args.te)

    simulator = ph.Simulator(ph.global_vars.sim, log_to_file=False).setup().initialize()
    cpp = simulator.cpp_sim
    first = np.asarray(cpp.composite_totals())
    print("level totals at t=0 (rows: levels):", *NAMES)
    print(first)
    first = first.sum(axis=0)
    scale = np.where(np.abs(first) > 0, np.abs(first), 1.0)
    print(f"{'step':>6}", *(f"{n:>12}" for n in NAMES), "  (drift / |initial|, mx: / mass)")
    for step in range(1, args.steps + 1):
        simulator.advance()
        if step % args.every == 0 or step == args.steps:
            now = np.asarray(cpp.composite_totals()).sum(axis=0)
            drift = (now - first) / scale
            drift[1:4] = (now[1:4] - first[1:4]) / first[0]  # momentum per mass: a velocity
            print(f"{step:>6}", *(f"{d:>12.3e}" for d in drift))
    simulator.reset()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cells", type=int, default=64)
    p.add_argument("--dx", type=float, default=0.2)
    p.add_argument("--dt", type=float, default=0.001)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--lower", type=int, default=20)
    p.add_argument("--upper", type=int, default=39)
    p.add_argument("--vx", type=float, default=0.5)
    p.add_argument("--te", type=float, default=0.5)
    p.add_argument("--bump", type=float, default=0.0)
    p.add_argument("--x0", type=float, default=2.0)
    p.add_argument("--width", type=float, default=0.5)
    p.add_argument("--ppc", type=int, default=100)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--coupling", nargs="*", default=[], metavar="KEY=VALUE")
    run(p.parse_args())


if __name__ == "__main__":
    main()
