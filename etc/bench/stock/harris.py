#!/usr/bin/env python3
"""The layouts' stock take: a double Harris sheet per dimension, each layout and allocator its own
run (permutor.py: a process a run, its timers and phlop's stats in a directory of its own).

  Patches: 20 cells a side (largest = smallest patch size), so level 0 is cut alike in any code.
  L0: one level, 100^dim cells
  L2: three levels, fixed boxes on the sheets (every run refines the same cells: tagging finds
      nothing to refine in 1D, without the X points): L1 the band of 5 cells either side of
      each sheet, L2 3 cells either side, both across the domain in the other directions but for
      the nesting buffer (a box one cell inside its coarser level's).
      3D 40x80x20 cells, 1D and 2D 100^dim

  PYTHONPATH=.:<pyphare>:<phlop> python3 etc/bench/stock/harris.py --ndim 1 --max_nbr_levels 1 3 \
      --model_layout AoSMapped SoAChunked --launches 1:1:8
  ... --builds    the modules the permutations need (./mkn.py commands), nothing run

Launches are mpirun:pools:threads. Every value of a key below can be given on the command line.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import permutor

LAYOUTS = ["AoSMapped", "AoSCMTS", "SoAChunked", "AoS4SoAChunked", "SoAChunkedWinTS"]
# PHARE as a layout: the same input on PHARE's own modules (--phare-build, pyphare beside it)
PHARE = "PHARE"
PHARE_BUILD = Path.home() / "git/phare/master/build"
GPU_LAYOUTS = ["AoSCMTS", "SoAChunked", "SoAChunkedWinTS"]

permutables = [
    ("ndim", [1]),
    ("max_nbr_levels", [1, 3]),
    ("model_layout", LAYOUTS),
    ("allocator", ["CPU"]),
    ("steps", [1]),  # one coarse step: every level's substeps
    ("ppc", [100]),
    ("patch", [20]),  # largest = smallest patch size, cells a side: the same level 0 in any code
]
# a rank and its threads (plamn only), a rank a core
launches = [{"mpirun": 1, "pools": 1, "threads": 8}, {"mpirun": 8, "pools": 1, "threads": 1}]

DL, DT, SHEET = 0.4, 0.001, 0.5  # cell size, time step, sheet half thickness (di)


def cells_of(ndim, levels):
    if levels > 1 and ndim == 3:
        return [40, 80, 20]
    return [100] * ndim


def refinement_boxes(ndim, cells, levels):
    """the bands around the sheets (across: x in 1D, y otherwise), in each level's index space"""
    if levels == 1:
        return {}
    across = 0 if ndim == 1 else 1
    boxes = {}
    # half widths across, in level 0 cells; along, the margin from the domain's edges in the
    #  level's cells: one inside the coarser level's boxes (nesting buffer 1), whose margin
    #  refined is 2 m + 1 ... 2 (n - m) - 2
    for level, half, margin in ((0, 5, 1), (1, 3, 3)):
        ratio = 2**level
        bands = {}
        for b, centre in enumerate((0.3, 0.7)):
            c = round(centre * cells[across])
            lower = [margin] * ndim
            upper = [n * ratio - 1 - margin for n in cells]
            lower[across], upper[across] = (c - half) * ratio, (c + half) * ratio - 1
            bands[f"B{b}"] = [tuple(lower), tuple(upper)]
        boxes[f"L{level}"] = bands
    return boxes


def skip(record):
    if record["model_layout"] == PHARE and record["pools"] * record["threads"] > 1:
        return True  # PHARE does not thread in a rank: a rank a core
    if record["allocator"] == "GPU_UNIFIED":
        return record["model_layout"] not in GPU_LAYOUTS
    return False


def env_of(record):
    """PHARE's runs: its build's modules first (pyphare imports pybindlibs.cpp_*), the record's
    pools and threads in its own environment variables, not the shell's (plamn's runs take them
    from the threading knob), and its scope timers' switch (plamn's is PLAMN_SCOPE_TIMING)"""
    if record["model_layout"] != PHARE:
        return {}
    paths = [str(PHARE_BUILD), str(PHARE_BUILD.parent / "pyphare")]
    rest = [p for p in os.environ.get("PYTHONPATH", "").split(":") if p and p != "."]
    return {"PYTHONPATH": ":".join(paths + rest),
            "PHARE_THREAD_POOLS": str(record["pools"]),
            "PHARE_THREADS_PER_POOL": str(record["threads"]),
            "PHARE_SCOPE_TIMING": "1"}


def simulator_of(record):
    if record["model_layout"] == PHARE:
        from pyphare.simulator.simulator import Simulator, startMPI

        startMPI()  # pyphare's: before anything asks the rank (plamn's starts its own)
        return Simulator
    import plamn.backend.phare as ph

    return ph.Simulator


def config(ndim, max_nbr_levels, model_layout, allocator, steps, ppc, patch=None, cells=None):
    """cells: the run's own (a smaller run to profile), else the case's"""
    phare = model_layout == PHARE
    if phare:
        import pyphare.pharein as ph
    else:
        import plamn.backend.phare as ph

    cells = cells or cells_of(ndim, max_nbr_levels)
    sim = ph.Simulation(
        time_step=DT,
        final_time=steps * DT,
        dl=[DL] * ndim,
        cells=cells,
        interp_order=1,
        refinement_boxes=refinement_boxes(ndim, cells, max_nbr_levels),
        hyper_resistivity=0.008,
        hyper_mode="spatial",
        resistivity=0.001,
        **({} if phare else {"model_layout": model_layout, "allocator": allocator}),
        # without them a level is one patch a rank (plamn), whatever SAMRAI picks (PHARE)
        **({"largest_patch_size": patch, "smallest_patch_size": patch} if patch else {}),
        diag_options={"format": "pharevtkhdf",
                      "options": {"dir": ".phare/diags", "mode": "overwrite"}},
        write_reports=False,
        strict=False,
    )
    lengths = [n * DL for n in cells]
    # the sheets across the last of x, y: x in 1D, y in 2D and 3D; the perturbation in (x, y)
    across = 0 if ndim == 1 else 1
    Ly = lengths[across]

    def S(y, y0):
        return 0.5 * (1.0 + np.tanh((y - y0) / SHEET))

    def density(*xyz):
        y = xyz[across]
        return 0.4 + 1.0 / np.cosh((y - Ly * 0.3) / SHEET) ** 2 + 1.0 / np.cosh(
            (y - Ly * 0.7) / SHEET) ** 2

    def perturbation(*xyz):
        """(dBx, dBy) around the two X points, none in 1D"""
        if ndim == 1:
            return 0.0, 0.0
        x, y = xyz[0], xyz[1]
        x0, y1, y2 = x - 0.5 * lengths[0], y - 0.3 * Ly, y - 0.7 * Ly
        dB, sigma = 0.1, 1.0
        e1, e2 = np.exp(-(x0**2 + y1**2) / sigma**2), np.exp(-(x0**2 + y2**2) / sigma**2)
        return -2 * dB * y1 * e1 + 2 * dB * y2 * e2, 2 * dB * x0 * e1 - 2 * dB * x0 * e2

    def reversal(*xyz):  # the field along the sheets, -1 outside, +1 between them
        y = xyz[across]
        return -1.0 + 2.0 * (S(y, Ly * 0.3) - S(y, Ly * 0.7))

    # 1D: the reversing component is By (transverse to x), 2D/3D Bx
    def bx(*xyz):
        return 0.0 * xyz[0] if ndim == 1 else reversal(*xyz) + perturbation(*xyz)[0]

    def by(*xyz):
        return reversal(*xyz) if ndim == 1 else perturbation(*xyz)[1]

    def bz(*xyz):
        return 0.0 * xyz[0]

    def T(*xyz):
        b2 = bx(*xyz) ** 2 + by(*xyz) ** 2 + bz(*xyz) ** 2
        temp = (0.7 - 0.5 * b2) / density(*xyz)
        assert np.all(temp > 0)
        return temp

    def vth(*xyz):
        return np.sqrt(T(*xyz))

    def zero(*xyz):
        return 0.0 * xyz[0]

    ph.MaxwellianFluidModel(
        bx=bx, by=by, bz=bz,
        protons={"charge": 1, "density": density, "nbr_part_per_cell": ppc, "init": {"seed": 12},
                 "vbulkx": zero, "vbulky": zero, "vbulkz": zero,
                 "vthx": vth, "vthy": vth, "vthz": vth},
    )
    ph.ElectronModel(closure="isothermal", Te=0.0)

    at = [steps * DT]  # written once, at the end: the run's io
    ph.FluidDiagnostics(quantity="bulkVelocity", write_timestamps=at)
    ph.FluidDiagnostics(quantity="density", write_timestamps=at, population_name="protons")
    for quantity in ["E", "B"]:
        ph.ElectromagDiagnostics(quantity=quantity, write_timestamps=at)
    return sim


def parse_cli():
    """--<key> values... per permutable, --launches m:p:t..., --builds, --phare-build <dir>"""
    global permutables, launches, PHARE_BUILD  # noqa: PLW0603 (the command line narrows the defaults)
    if permutor.CHILD_ARG in sys.argv:
        return False
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for key, values in permutables:
        # the refinement boxes are L0's and L1's: one level, or three
        choices = [1, 3] if key == "max_nbr_levels" else None
        parser.add_argument(f"--{key}", nargs="+", type=type(values[0]), choices=choices)
    parser.add_argument("--launches", nargs="+")
    parser.add_argument("--builds", action="store_true")
    parser.add_argument("--phare-build", type=Path, default=PHARE_BUILD,
                        help="PHARE's CMake build directory, its pyphare beside it [%(default)s]")
    args = vars(parser.parse_args())
    PHARE_BUILD = args["phare_build"]
    permutables = [(k, args[k] or v) for k, v in permutables]
    if args["launches"]:
        launches = [dict(zip(permutor.LAUNCH_KEYS, map(int, s.split(":"))))
                    for s in args["launches"]]
    return args["builds"]


def builds():
    """the ./mkn.py commands for the modules the permutations need, one per dim and allocator"""
    values = dict(permutables)
    for ndim in values["ndim"]:
        for alloc in values["allocator"]:
            layouts = [layout for layout in values["model_layout"] if layout != PHARE
                       and not skip({"allocator": alloc, "model_layout": layout, "mpirun": 1})]
            if not layouts:
                continue
            settings = "res/mkn/clang_cuda_mpi" if alloc == "GPU_UNIFIED" else "res/mkn/mpi"
            print(f"./mkn.py --dim {ndim} --layout {' '.join(layouts)} --allocator {alloc}"
                  f" --no-etc --jobs 4 --scope-flags 1=time,io 2=time,io -- -q -g 0 -x {settings}")
    if PHARE in values["model_layout"]:
        targets = " ".join(f"cpp_{n}_1_{2 * n}" for n in values["ndim"])
        print(f"ninja -C {PHARE_BUILD} -j 4 {targets}")


if __name__ == "__main__":
    if parse_cli():
        builds()
    else:
        permutor.execute(config, permutables, launches, skip=skip, env_of=env_of,
                         simulator_of=simulator_of)
