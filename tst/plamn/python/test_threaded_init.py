"""the initialization on the thread pools (solver/hybrid/initialize.hpp: load_particles,
fields_from_functions) gives the run it gives on one thread: a 2D level and a refined one on
AoSMapped (a per patch mover), seeded, each level's fields, ion density and particles after
initialize the same bits with 1 pool x 1 thread and with 2 pools x 2 threads. The profiles are
python's: evaluated on the calling thread, the draws on the pools
"""

import os
import unittest

import numpy as np

import plamn.backend.phare as ph

from tst.plamn.python.test_work_modes import state

CELLS = (40, 40)
DL = (0.2, 0.2)
PATCH = (10, 10)
ENV = ("PHARE_THREAD_POOLS", "PHARE_THREADS_PER_POOL")


def config():
    ph.global_vars.sim = None
    ph.clearDict()
    sim = ph.Simulation(
        model_layout="AoSMapped",
        time_step_nbr=1,
        time_step=0.005,
        cells=CELLS,
        dl=DL,
        largest_patch_size=PATCH,
        smallest_patch_size=PATCH,
        refinement_boxes={"L0": {"B0": [(10, 10), (25, 25)]}},
    )
    L = [c * d for c, d in zip(CELLS, DL)]

    def wave(x, y):
        return 1.0 + 0.2 * np.cos(2 * np.pi * x / L[0]) * np.cos(2 * np.pi * y / L[1])

    def const(v):
        return lambda x, y: v + 0.0 * x

    protons = {
        "charge": 1,
        "density": wave,
        "vbulkx": lambda x, y: 0.2 * wave(x, y),
        "vbulky": const(0.1),
        "vbulkz": const(0.0),
        "vthx": const(0.5),
        "vthy": lambda x, y: 0.4 * wave(x, y),
        "vthz": const(0.5),
        "nbr_part_per_cell": 20,
        "init": {"seed": 1234},
    }
    ph.MaxwellianFluidModel(
        bx=const(1.0),
        by=lambda x, y: 0.1 * wave(x, y),
        bz=const(0.2),
        protons=protons,
    )
    ph.ElectronModel(closure="isothermal", Te=0.0)
    return sim


class ThreadedInitTest(unittest.TestCase):
    def setUp(self):
        self.env = {k: os.environ.get(k) for k in ENV}

    def tearDown(self):
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def initialized(self, pools, threads):
        os.environ["PHARE_THREAD_POOLS"] = str(pools)
        os.environ["PHARE_THREADS_PER_POOL"] = str(threads)
        simulator = ph.Simulator(config(), log_to_file=False).setup().initialize()
        try:
            return state(simulator)
        finally:
            simulator.reset()

    def test_the_pools_give_the_serial_initialization(self):
        ph.startMPI()
        serial = self.initialized(1, 1)
        pooled = self.initialized(2, 2)
        self.assertEqual(sorted(serial), sorted(pooled))
        self.assertIn("L1_particles", serial)  # the refined level made
        for k in serial:
            np.testing.assert_array_equal(serial[k], pooled[k], err_msg=k)


if __name__ == "__main__":
    unittest.main()
