"""a uniform plasma, levels declared as slabs centred in y (the whole of x, z): level l + 1 over
FINE[l] of level l's y extent, as damn's etc/bench/exec/step.cpp models them; cells and ppc from
harris_steps.py (CELLS=, PPC=, few particles a cell: a large level 0 in memory), one coarse step
to time:
    CONFIG=slabs.py CELLS=4000,4000 PPC=2 FINE=0.1,0.1 PATCH=50 python3 -Ou harris_steps.py ...
"""

import os

import pyphare.pharein as ph

cells = (2000, 2000)
dl = (0.4, 0.4)
time_step = 0.001
final_time = 0.001
ppc = 2


def slabs(cells, fine):
    """{"L0": {"B0": [lower, upper]}, ...}: level l's box, which level l + 1 refines, in level l's
    cells; in x (z) a cell of level l inside level l's own box (the nesting buffer)"""
    boxes, lo, hi = {}, 0.0, float(cells[1])  # the slab's y extent, level 0 cells
    lower, upper = [0] * len(cells), [c - 1 for c in cells]  # level l's box, its cells
    for level, f in enumerate(fine):
        mid, half = (lo + hi) / 2, (hi - lo) * f / 2
        lo, hi = mid - half, mid + half
        ratio = 2**level
        lower = [x + 1 for x in lower]
        upper = [x - 1 for x in upper]
        lower[1], upper[1] = int(lo * ratio), int(hi * ratio) - 1
        boxes[f"L{level}"] = {"B0": [list(lower), list(upper)]}
        lower = [2 * x for x in lower]  # level l + 1's cells
        upper = [2 * x + 1 for x in upper]
    return boxes


def config(layout=None):
    fine = [float(f) for f in os.environ.get("FINE", "0.1,0.1").split(",")]
    sim = ph.Simulation(
        time_step=time_step,
        final_time=final_time,
        dl=dl[: len(cells)] if len(dl) >= len(cells) else (dl[0],) * len(cells),
        cells=cells,
        refinement_boxes=slabs(cells, fine),
        max_nbr_levels=len(fine) + 1,
        hyper_resistivity=0.008,
        resistivity=0.001,
        write_reports=False,
        strict=False,
        **({"model_layout": layout} if layout else {}),
    )

    def density(*xyz):
        return 1.0

    def bx(*xyz):
        return 1.0

    def zero(*xyz):
        return 0.0

    def vth(*xyz):
        return 0.3

    ph.MaxwellianFluidModel(
        bx=bx,
        by=zero,
        bz=zero,
        protons={
            "charge": 1,
            "density": density,
            "vbulkx": zero,
            "vbulky": zero,
            "vbulkz": zero,
            "vthx": vth,
            "vthy": vth,
            "vthz": vth,
            "nbr_part_per_cell": ppc,
            "init": {"seed": 12},
        },
    )
    ph.ElectronModel(closure="isothermal", Te=0.0)
    return sim
