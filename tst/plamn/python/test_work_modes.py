"""the work modes (ph.work_mode, doc/simulator/work_mode.md) give the same run: a 2D level and a
refined one on AoSMapped (a per patch mover) over thread pools, each rank's fields, ion density
and particles after the steps the same bits in whole_patch and distance_first_overlaps. The
copies are in flight on more than one rank only:

    mpirun -n 3 python3 -m tst.plamn.python.test_work_modes   (phlop: --tags mpi)
"""

import os
import unittest

import numpy as np

import plamn.backend.phare as ph

CELLS = (40, 40)
DL = (0.2, 0.2)
PATCH = (10, 10)
STEPS = 3


def config(mode):
    ph.global_vars.sim = None
    ph.clearDict()
    sim = ph.Simulation(
        model_layout="AoSMapped",
        time_step_nbr=STEPS,
        time_step=0.005,
        cells=CELLS,
        dl=DL,
        largest_patch_size=PATCH,
        smallest_patch_size=PATCH,
        refinement_boxes={"L0": {"B0": [(10, 10), (25, 25)]}},
        hyper_resistivity=0.001,
        resistivity=0.001,
        work_mode=ph.work_mode(mode=mode),
    )
    L = [c * d for c, d in zip(CELLS, DL)]

    def wave(x, y):
        return 1.0 + 0.2 * np.cos(2 * np.pi * x / L[0]) * np.cos(2 * np.pi * y / L[1])

    def const(v):
        return lambda x, y: v + 0.0 * x

    ph.MaxwellianFluidModel(
        bx=const(1.0),
        by=lambda x, y: 0.1 * wave(x, y),
        bz=const(0.0),
        protons={
            "charge": 1,
            "density": wave,
            "vbulkx": lambda x, y: 0.2 * wave(x, y),
            "vbulky": const(0.1),
            "vbulkz": const(0.0),
            "vthx": const(0.5),
            "vthy": const(0.5),
            "vthz": const(0.5),
            "nbr_part_per_cell": 20,
            "init": {"seed": 1234},
        },
    )
    ph.ElectronModel(closure="isothermal", Te=0.0)
    return sim


def state(simulator):
    """this rank's every level's fields, density and particles (gaps dropped, sorted)"""
    out = {}
    dw = simulator.data_wrangler()
    for ln in range(simulator.cpp_sim.n_levels()):
        lvl = dw.getHybridPatchLevel(ln)
        if not lvl.getNi():  # no patch of it here
            continue
        for c in "xyz":
            for q, get in (("B", lvl.getB), ("E", lvl.getE)):
                out[f"L{ln}_{q}{c}"] = np.concatenate([np.ravel(p.data) for p in get(c)])
        out[f"L{ln}_N"] = np.concatenate([np.ravel(p.data) for p in lvl.getNi()])
        cols = []
        for p in lvl.getParticles("protons"):
            comps = p.data.components()
            cols.append(np.array([np.asarray(comps[k], dtype=float) for k in sorted(comps)]))
        c = np.concatenate(cols, axis=1)
        c = c[:, c[sorted(comps).index("weight")] > 0]
        out[f"L{ln}_particles"] = c[:, np.lexsort(c[::-1])]
    return out


class WorkModesTest(unittest.TestCase):
    def setUp(self):
        self.pools = os.environ.get("PHARE_THREAD_POOLS")
        os.environ["PHARE_THREAD_POOLS"] = "2"  # the patch work on the pools

    def tearDown(self):
        if self.pools is None:
            os.environ.pop("PHARE_THREAD_POOLS")
        else:
            os.environ["PHARE_THREAD_POOLS"] = self.pools

    def run_(self, mode):
        simulator = ph.Simulator(config(mode), log_to_file=False).setup().initialize()
        try:
            for _ in range(STEPS):
                simulator.advance()
            return state(simulator)
        finally:
            simulator.reset()

    def test_the_modes_are_the_same_run(self):
        ph.startMPI()
        whole = self.run_("whole_patch")
        overlapped = self.run_("distance_first_overlaps")
        self.assertEqual(sorted(whole), sorted(overlapped))
        for k in whole:
            np.testing.assert_array_equal(whole[k], overlapped[k], err_msg=k)

    def test_a_mode_not_known_raises(self):
        with self.assertRaises(ValueError):
            ph.work_mode(mode="fastest")


if __name__ == "__main__":
    unittest.main()
