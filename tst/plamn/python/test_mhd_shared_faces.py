"""every patch holding a B face or ghost holds the same value for it (PHARE's
tests/simulator/test_mhd_shared_faces.py, and the case of PHAREHUB/PHARE#1133)

MHD computes the faces and edges several patches share once per patch, from each patch's own
ghosts: nothing makes the copies agree afterwards (no max schedule), so a ghost two patches fill
differently diverges. Two layouts on three levels, 2D Orszag-Tang, two steps:

nested: level 2 one level-1 cell inside level 1, its ghosts reach past level 1 (refined from
level 0 through level 1's level ghosts); and the same with y closed (reflective, open), the
level-0 patches on it sharing ghosts past the domain.

face adjacent (PHARE#1133): level 1 is A and Q, with a hole right of A and below Q; level 2's
D1 has ghosts cutting a level-0 cell whose far face only Q holds (Q's cells start past them).
A ghost fill that takes sources by cell overlap misses Q, leaves that face refined from level 0,
and the divergence free touch up spreads it into D1's ghosts: D1 and D2 then differ on their
shared faces. The control moves Q one level-0 cell down (its cells in D1's reach).

needs the 2D MHD module: ./mkn.py --mhd --dim 2 --layout AoS --reconstruction WENOZ
--limiter None --riemann Rusanov
"""

import importlib.util
import shutil
import unittest
from pathlib import Path

import numpy as np

import plamn
import plamn.backend.phare as ph

CELLS = (40, 40)
TIME_STEP = 0.001
STEPS = 2

MODULE = "plamn.plamn_cpp_2_AoS_CPU_WENOZ_None_Rusanov"

# level 1 spans level-1 cells [20, 59], level 2 one cell less on each side
NESTED = {"L0": {"B0": [(10, 10), (29, 29)]}, "L1": {"B0": [(21, 21), (58, 58)]}}

# PHARE#1133: A = [8,4]-[15,19], Q = [16,13]-[23,19] (level-0 cells); D1, D2 (level-1 cells)
FACE_ADJACENT = {
    "L0": {"B0": [(8, 4), (15, 19)], "B1": [(16, 13), (23, 19)]},
    "L1": {"B0": [(20, 12), (30, 21)], "B1": [(20, 22), (30, 31)]},
}
# the control: Q one level-0 cell lower, its cells in D1's fill
FACE_ADJACENT_CONTROL = {
    "L0": {"B0": [(8, 4), (15, 19)], "B1": [(16, 12), (23, 19)]},
    "L1": FACE_ADJACENT["L1"],
}

# x stays periodic, and so does the Orszag-Tang profile along it
Y_BOUNDARIES = {"ylower": {"type": "reflective"}, "yupper": {"type": "open"}}

CASES = {
    "nested": dict(boxes=NESTED),
    "nested_y_closed": dict(boxes=NESTED, domain_boundaries=Y_BOUNDARIES),
    "face_adjacent": dict(boxes=FACE_ADJACENT),
    "face_adjacent_control": dict(boxes=FACE_ADJACENT_CONTROL),
}


def config(diag_dir, boxes, **kwargs):
    ph.global_vars.sim = None
    ph.clearDict()
    sim = ph.Simulation(
        time_step=TIME_STEP,
        time_step_nbr=STEPS,
        cells=CELLS,
        dl=(1.0 / CELLS[0], 1.0 / CELLS[1]),
        refinement_boxes=boxes,
        smallest_patch_size=6,
        largest_patch_size=10,
        nesting_buffer=1,
        strict=True,
        hyper_mode="spatial",
        eta=0.0,
        nu=0.0,
        gamma=5.0 / 3.0,
        reconstruction="WENOZ",
        limiter="None",
        riemann="Rusanov",
        mhd_timestepper="TVDRK3",
        hall=False,
        model_options=["MHDModel"],
        max_mhd_level=3,
        diag_options={"format": "phareh5", "options": {"dir": diag_dir, "mode": "overwrite"}},
        **kwargs,
    )

    B0 = 1.0 / np.sqrt(4.0 * np.pi)

    def zero(x, y):
        return 0.0 * x

    ph.MHDModel(
        density=lambda x, y: 25.0 / (36.0 * np.pi) + 0.0 * x,
        vx=lambda x, y: -np.sin(2.0 * np.pi * y),
        vy=lambda x, y: np.sin(2.0 * np.pi * x),
        vz=zero,
        bx=lambda x, y: -B0 * np.sin(2.0 * np.pi * y),
        by=lambda x, y: B0 * np.sin(4.0 * np.pi * x),
        bz=zero,
        p=lambda x, y: 5.0 / (12.0 * np.pi) + 0.0 * x,
    )
    ph.ElectromagDiagnostics(quantity="B", write_timestamps=TIME_STEP * np.arange(STEPS + 1))
    return sim


class MHDSharedFacesTest(unittest.TestCase):
    def setUp(self):
        if importlib.util.find_spec(MODULE) is None:
            self.skipTest(f"no {MODULE}: see the module docstring")
        ph.startMPI()
        # the same on every rank (diagnostics are written collectively), per rank count: phlop
        #  runs the test on 1 and on 3 ranks at the same time
        self.dir = Path("phare_outputs/plamn_test_mhd_shared_faces") / f"np{plamn.etc.mpi_size()}"

    def tearDown(self):
        ph.global_vars.sim = None
        ph.clearDict()
        plamn.etc.mpi_barrier()
        if plamn.etc.mpi_rank() == 0:
            shutil.rmtree(self.dir, ignore_errors=True)

    def check(self, boxes, domain_boundaries=None):
        from pyphare.core import box as boxm
        from pyphare.pharesee.geometry import hierarchy_overlaps
        from pyphare.pharesee.hierarchy import hierarchy_from

        kwargs = {"domain_boundaries": domain_boundaries} if domain_boundaries else {}
        sim = config(str(self.dir), boxes, **kwargs)
        ph.Simulator(sim, log_to_file=False).run().reset()
        plamn.etc.mpi_barrier()
        if plamn.etc.mpi_rank() == 0:  # every rank's patches are in the file
            hier = hierarchy_from(h5_filename=str(self.dir / "EM_B.h5"))
            for time in TIME_STEP * np.arange(STEPS + 1):
                overlaps = hierarchy_overlaps(hier, time)
                self.assertEqual(sorted(overlaps), [0, 1, 2])
                for ilvl, level_overlaps in overlaps.items():
                    for overlap in level_overlaps:
                        box, offsets = overlap["box"], overlap["offset"]
                        if domain_boundaries and any(o[1] for o in offsets):
                            continue  # hierarchy_overlaps takes every direction as periodic
                        values = [
                            boxm.select(
                                pd.dataset,
                                boxm.amr_to_local(box, boxm.shift(pd.ghost_box, offset)),
                            )
                            for pd, offset in zip(overlap["pdatas"], offsets)
                        ]
                        np.testing.assert_array_equal(
                            *values, err_msg=f"level {ilvl} at t={time} on {box}"
                        )

    def test_shared_B_values_agree(self):
        for name, case in CASES.items():
            with self.subTest(case=name):
                self.check(case["boxes"], case.get("domain_boundaries"))


if __name__ == "__main__":
    unittest.main()
