"""particles without a simulation (plamn.particles): a seeded Maxwellian load over a patch's cells
gives the simulation's own initial particles there, bit for bit

    PYTHONPATH=.:<pyphare wrangler>/pyphare:tst/plamn/python \
        python3 -m phlop.run.test_cases -i tst/plamn/python/test_standalone_particles.py

PLAMN_TEST_PERMUTATION=ndim,layout,allocator picks the simulator module (default 1,AoSMapped,CPU);
it must be built
"""

import os
import unittest

import numpy as np

import plamn
import plamn.backend.phare as ph
import plamn.particles as pp

NDIM, LAYOUT, ALLOCATOR = os.environ.get("PLAMN_TEST_PERMUTATION", "1,AoSMapped,CPU").split(",")
NDIM = int(NDIM)
CELLS = {1: 40, 2: 20, 3: 12}[NDIM]
PATCH = CELLS // 2
DL = 0.25
L = CELLS * DL


def wave(*xyz):
    """a profile that differs from cell to cell (its own per dimension)"""
    out = 1.0
    for i, x in enumerate(xyz):
        out = out + 0.2 * np.cos(2 * np.pi * (i + 1) * x / L)
    return out


def declaration():
    """the population: seeded, non uniform, every option given"""
    return {
        "charge": 1,
        "density": wave,
        "vbulkx": lambda *xyz: 0.1 * wave(*xyz),
        "vbulky": lambda *xyz: -0.05 * wave(*xyz),
        "vthx": lambda *xyz: 0.1 + 0.01 * wave(*xyz),
        "nbr_part_per_cell": 20,
        "init": {"seed": 7},
        "density_background": 0.1,
        "draws": "counter",
    }


def config():
    ph.global_vars.sim = None
    ph.clearDict()
    sim = ph.Simulation(
        interp_order=1,
        smallest_patch_size=PATCH,
        largest_patch_size=PATCH,
        time_step=0.001,
        time_step_nbr=1,
        cells=[CELLS] * NDIM,
        dl=[DL] * NDIM,
        diag_options={},
        model_layout=LAYOUT,
        allocator=ALLOCATOR,
    )
    ph.MaxwellianFluidModel(protons=declaration())
    ph.ElectronModel(closure="isothermal", Te=0.0)
    return sim


def columns(particles):
    """the particles' columns (weight, iCells, deltas, v), gaps dropped, sorted on every column"""
    comps = particles.components()
    xyz = "xyz"[:NDIM]
    names = ["weight", *(f"iCell_{c}" for c in xyz), *(f"delta_{c}" for c in xyz)]
    names += [f"v_{c}" for c in "xyz"]
    cols = np.array([np.asarray(comps[name], dtype=float) for name in names])
    cols = cols[:, cols[0] > 0]
    return cols[:, np.lexsort(cols[::-1])]


class StandaloneParticlesTest(unittest.TestCase):
    def setUp(self):
        self.sim = config()
        self.simulator = ph.Simulator(self.sim, log_to_file=False).setup().initialize()
        self.cpp = plamn.cpp_lib(self.sim)

    def tearDown(self):
        self.simulator.reset()

    def test_a_load_is_the_simulations(self):
        entry = pp.population(NDIM, "protons", **declaration())
        dx = [DL] * NDIM
        patches = self.simulator.data_wrangler().getPatchLevel(0).getParticles("protons")
        self.assertGreater(len(patches), 0)
        for patch in patches:
            lower, upper = list(patch.lower), list(patch.upper)
            layout = pp.patch_layout(self.cpp, lower, upper, dx)
            np.testing.assert_array_equal(layout.origin, patch.origin)
            standalone = columns(pp.maxwellian(self.cpp, layout, "protons", entry))
            simulated = columns(patch.data)
            self.assertEqual(standalone.shape[1], 20 * np.prod(np.add(upper, 1) - lower))
            np.testing.assert_array_equal(standalone, simulated)

    def test_the_count_is_the_loads(self):
        entry = pp.population(NDIM, "protons", **declaration())
        layout = pp.patch_layout(self.cpp, [0] * NDIM, [PATCH - 1] * NDIM, [DL] * NDIM)
        init = self.cpp.MaxwellianInitializer(pp.profiles(entry), pp.spec("protons", entry))
        self.assertEqual(
            init.nbr_particles(layout),
            len(columns(pp.maxwellian(self.cpp, layout, "protons", entry))[0]),
        )

    def test_arrays_round_trip(self):
        """a load's columns, given back as arrays, are the same particles"""
        entry = pp.population(NDIM, "protons", **declaration())
        layout = pp.patch_layout(self.cpp, [0] * NDIM, [PATCH - 1] * NDIM, [DL] * NDIM)
        loaded = columns(pp.maxwellian(self.cpp, layout, "protons", entry))
        weight, icell = loaded[0], loaded[1 : 1 + NDIM].T.astype(int)
        delta, v = loaded[1 + NDIM : 1 + 2 * NDIM].T, loaded[1 + 2 * NDIM :].T
        order = np.random.default_rng(3).permutation(len(weight))  # any order in
        given = pp.from_arrays(
            self.cpp, layout, weight[order], icell[order], delta[order], v[order]
        )
        np.testing.assert_array_equal(columns(given), loaded)

    def test_arrays_outside_the_layout_throw(self):
        layout = pp.patch_layout(self.cpp, [0] * NDIM, [PATCH - 1] * NDIM, [DL] * NDIM)
        with self.assertRaises(RuntimeError):
            pp.from_arrays(self.cpp, layout, [1.0], [[PATCH] * NDIM], [[0.5] * NDIM], [[0.0] * 3])


if __name__ == "__main__":
    unittest.main()
