"""the initialization in phases from python (plamn.hier): level by level it is initialize(), and a
level's particles set from python are the run's (its moments and the finer levels follow them)

    PYTHONPATH=.:<pyphare wrangler>/pyphare:tst/plamn/python \
        python3 -m phlop.run.test_cases -i tst/plamn/python/test_init_phases.py

PLAMN_TEST_PERMUTATION=ndim,layout,allocator picks the simulator module (default 1,AoSMapped,CPU);
it must be built
"""

import gc
import os
import unittest

import numpy as np

import plamn
import plamn.backend.phare as ph
import plamn.particles as pp
from plamn import hier

NDIM, LAYOUT, ALLOCATOR = os.environ.get("PLAMN_TEST_PERMUTATION", "1,AoSMapped,CPU").split(",")
NDIM = int(NDIM)
CELLS = {1: 40, 2: 20, 3: 12}[NDIM]
PATCH = CELLS // 2
DL = 0.25
L = CELLS * DL
REFINED = ([CELLS // 4] * NDIM, [3 * CELLS // 4 - 1] * NDIM)  # level 1, in level 0's cells


def wave(*xyz):
    out = 1.0
    for i, x in enumerate(xyz):
        out = out + 0.2 * np.cos(2 * np.pi * (i + 1) * x / L)
    return out


def declaration(density=wave):
    return {
        "charge": 1,
        "density": density,
        "vbulkx": lambda *xyz: 0.1 * wave(*xyz),
        "vthx": lambda *xyz: 0.1 + 0.01 * wave(*xyz),
        "nbr_part_per_cell": 20,
        "init": {"seed": 7},
    }


def config(density=wave, refined=True, alphas=False):
    ph.global_vars.sim = None
    ph.clearDict()
    lo, up = REFINED
    sim = ph.Simulation(
        interp_order=1,
        smallest_patch_size=PATCH,
        largest_patch_size=PATCH,
        time_step=0.001,
        time_step_nbr=1,
        cells=[CELLS] * NDIM,
        dl=[DL] * NDIM,
        **({"refinement_boxes": {"L0": {"B0": [tuple(lo), tuple(up)]}}} if refined else {}),
        diag_options={},
        model_layout=LAYOUT,
        allocator=ALLOCATOR,
    )
    ph.MaxwellianFluidModel(
        bx=lambda *xyz: 1.0 + 0.1 * wave(*xyz),
        protons=declaration(density),
        **({"alphas": {**declaration(), "charge": 2, "init": {"seed": 11}}} if alphas else {}),
    )
    ph.ElectronModel(closure="isothermal", Te=0.0)
    return sim


def level1_boxes():
    lo, up = REFINED
    return [([2 * v for v in lo], [2 * v + 1 for v in up])]


def state(simulator):
    """every level's fields, density and particles (gaps dropped, sorted), as arrays"""
    out = {}
    dw = simulator.data_wrangler()
    for ln in range(simulator.cpp_sim.n_levels()):
        lvl = dw.getHybridPatchLevel(ln)
        for c in "xyz":
            for q, get in (("B", lvl.getB), ("E", lvl.getE)):
                out[f"L{ln}_{q}{c}"] = np.concatenate([np.ravel(p.data) for p in get(c)])
        out[f"L{ln}_N"] = np.concatenate([np.ravel(p.data) for p in lvl.getNi()])
        for pop in simulator.simulation.model.populations:
            cols = []
            for p in lvl.getParticles(pop):
                comps = p.data.components()
                cols.append(np.array([np.asarray(comps[k], dtype=float) for k in sorted(comps)]))
            c = np.concatenate(cols, axis=1)
            c = c[:, c[sorted(comps).index("weight")] > 0]
            key = "particles" if pop == "protons" else f"{pop}_particles"
            out[f"L{ln}_{key}"] = c[:, np.lexsort(c[::-1])]
    return out


class InitPhasesTest(unittest.TestCase):
    def tearDown(self):
        if getattr(self, "simulator", None):
            self.simulator.reset()

    def run_(self, sim, init, steps=1):
        """sim's state after init(simulator) and after steps more"""
        self.simulator = ph.Simulator(sim, log_to_file=False).setup()
        init(self.simulator)
        initial = state(self.simulator)
        for _ in range(steps):
            self.simulator.advance()
        stepped = state(self.simulator)
        self.simulator.reset()
        self.simulator = None
        return initial, stepped

    def assertSameRuns(self, a, b):
        """bit for bit on the host; on the device the deposits' sums are in no fixed order (two
        initialize() differ by ~1e-15): the initial particles exact, the rest within rounding"""
        for when, (x, y) in enumerate(zip(a, b)):
            self.assertEqual(sorted(x), sorted(y))
            for k in x:
                if ALLOCATOR == "CPU" or (when == 0 and k.endswith("particles")):
                    np.testing.assert_array_equal(x[k], y[k], err_msg=k)
                else:
                    np.testing.assert_allclose(x[k], y[k], rtol=0, atol=1e-12, err_msg=k)

    def phases(self, particles=None):
        def init(simulator):
            hier.init_level(
                simulator, 0, [hier.domain_box(simulator.simulation)], particles=particles
            )
            hier.init_level(simulator, 1, level1_boxes())
            hier.finish_init(simulator)

        return init

    def test_the_phases_are_initialize(self):
        expected = self.run_(config(), lambda s: s.initialize())
        self.assertSameRuns(expected, self.run_(config(), self.phases()))

    def test_particles_set_are_the_runs(self):
        """the input's density another one, level 0's particles set from the first: the run is
        the first's (its moments, E, level 1 split from them)"""
        expected = self.run_(config(), lambda s: s.initialize())
        entry = pp.population(NDIM, "protons", **declaration())
        cpp = plamn.cpp_lib(config())

        def load(layout):
            return pp.maxwellian(cpp, layout, "protons", entry)

        other = self.run_(
            config(density=lambda *xyz: 2 * wave(*xyz)), self.phases({"protons": load})
        )
        self.assertSameRuns(expected, other)

    def test_added_levels_are_refinement_boxes(self):
        expected = self.run_(config(), lambda s: s.initialize())

        def levels():
            sim = config(refined=False)
            sim.add_level(hier.HybridLevel())
            sim.add_level(hier.HybridLevel([REFINED]))
            return sim

        self.assertSameRuns(expected, self.run_(levels(), lambda s: s.initialize()))

    def test_a_maxwell_level_is_its_own_load(self):
        """level 1 loaded from the input's declaration (its draws keyed by level 1): each patch
        its standalone load, level 0 as without it"""
        sim = config(refined=False)
        sim.add_level(hier.HybridLevel())
        sim.add_level(hier.HybridLevel([REFINED], initialize="maxwell"))
        self.simulator = ph.Simulator(sim, log_to_file=False).setup().initialize()
        entry = pp.population(NDIM, "protons", **declaration())
        lvl = self.simulator.data_wrangler().getHybridPatchLevel(1)
        layouts = lvl.getLayouts()
        self.assertGreater(len(layouts), 0)
        got = state(self.simulator)
        loaded = got["L1_particles"]
        alone = [
            pp.maxwellian(self.simulator.cpp_lib, layout, "protons", entry)
            for layout in layouts.values()
        ]
        cols = []
        for a in alone:
            comps = a.components()
            cols.append(np.array([np.asarray(comps[k], dtype=float) for k in sorted(comps)]))
        c = np.concatenate(cols, axis=1)
        c = c[:, c[sorted(comps).index("weight")] > 0]
        np.testing.assert_array_equal(loaded, c[:, np.lexsort(c[::-1])])
        self.simulator.reset()
        self.simulator = None
        expected = self.run_(config(), lambda s: s.initialize(), steps=0)[0]
        np.testing.assert_array_equal(got["L0_particles"], expected["L0_particles"])
        self.assertFalse(np.array_equal(got["L1_particles"], expected["L1_particles"]))

    def test_a_level_declares_its_own_populations(self):
        """level 0's protons declared on the level: the run is the one whose input declares them"""
        expected = self.run_(config(), lambda s: s.initialize())
        sim = config(density=lambda *xyz: 2 * wave(*xyz), refined=False)
        sim.add_level(hier.HybridLevel(protons=declaration()))
        sim.add_level(hier.HybridLevel([REFINED]))
        self.assertSameRuns(expected, self.run_(sim, lambda s: s.initialize()))

    def test_populations_a_level_omits_are_the_inputs(self):
        """a maxwell level declaring protons only: its alphas the input's load, not refined"""

        def levels(**populations):
            sim = config(refined=False, alphas=True)
            sim.add_level(hier.HybridLevel())
            sim.add_level(hier.HybridLevel([REFINED], initialize="maxwell", **populations))
            return sim

        expected = self.run_(levels(), lambda s: s.initialize())
        declared = self.run_(levels(protons=declaration()), lambda s: s.initialize())
        self.assertSameRuns(expected, declared)

    def test_a_failed_declared_level_is_retried(self):
        """a declared level's particles throwing once: initialize() again is the run"""
        failing = [False]

        def levels():
            sim = config(refined=False)
            sim.add_level(hier.HybridLevel())

            def make(layout, name):
                if failing[0]:
                    failing[0] = False
                    raise RuntimeError("once")
                entry = sim.model.model_dict[name]
                return pp.maxwellian(self.simulator.cpp_lib, layout, name, entry)

            sim.add_level(hier.HybridLevel([REFINED], initialize=make))
            return sim

        expected = self.run_(levels(), lambda s: s.initialize())

        def init(simulator):
            failing[0] = True
            with self.assertRaises(ValueError):  # pyphare's, from the callback's
                simulator.initialize()
            self.assertFalse(failing[0])
            simulator.initialize()

        self.assertSameRuns(expected, self.run_(levels(), init))

    def test_levels_misdeclared_raise(self):
        with self.assertRaises(ValueError):  # level 0 is the domain
            config(refined=False).add_level(hier.HybridLevel([REFINED]))
        with self.assertRaises(ValueError):  # refinement_boxes given
            config().add_level(hier.HybridLevel())
        with self.assertRaises(ValueError):  # not a way to initialize
            hier.HybridLevel(initialize="magic")
        with self.assertRaises(ValueError):
            hier.HybridLevel(initialize="refine", protons=declaration())

    def test_a_failed_initialize_is_retried(self):
        """the density throwing once, part way through the particles (a patch loaded): the
        retry from nothing is the run (no level, phase or particle of the failed attempt left)"""
        expected = self.run_(config(), lambda s: s.initialize())
        calls, armed = [0], [False]

        def density(*xyz):
            if armed[0]:
                calls[0] += 1
                if calls[0] == 2:
                    armed[0] = False
                    raise RuntimeError("once")
            return wave(*xyz)

        def init(simulator):
            armed[0] = True
            with self.assertRaises(ValueError):
                simulator.initialize()
            self.assertFalse(armed[0])
            simulator.initialize()

        self.assertSameRuns(expected, self.run_(config(density=density), init))

    def test_a_failed_particles_phase_is_retried(self):
        """by hand: init_particles throwing part way, then again: one load, the run's"""
        expected = self.run_(config(), lambda s: s.initialize())
        calls, armed = [0], [False]

        def density(*xyz):
            if armed[0]:
                calls[0] += 1
                if calls[0] == 2:
                    armed[0] = False
                    raise RuntimeError("once")
            return wave(*xyz)

        def init(simulator):
            cpp, InitFrom = simulator.cpp_sim, simulator.cpp_lib.InitFrom
            cpp.make_level(0, [hier.domain_box(simulator.simulation)])
            cpp.init_fields(0, InitFrom.functions)
            armed[0] = True
            with self.assertRaises(RuntimeError):
                cpp.init_particles(0, InitFrom.functions)
            self.assertFalse(armed[0])
            cpp.init_particles(0, InitFrom.functions)
            cpp.init_moments(0)
            hier.init_level(simulator, 1, level1_boxes())
            hier.finish_init(simulator)

        self.assertSameRuns(expected, self.run_(config(density=density), init))

    def test_finish_init_once(self):
        self.simulator = ph.Simulator(config(), log_to_file=False).setup().initialize()
        with self.assertRaises(RuntimeError):
            self.simulator.cpp_sim.finish_init()

    def test_out_of_order_throws(self):
        self.simulator = ph.Simulator(config(), log_to_file=False).setup()
        cpp, InitFrom = self.simulator.cpp_sim, self.simulator.cpp_lib.InitFrom
        with self.assertRaises(RuntimeError):  # level 1 before level 0
            cpp.make_level(1, level1_boxes())
        cpp.make_level(0, [hier.domain_box(self.simulator.simulation)])
        with self.assertRaises(RuntimeError):  # particles before fields
            cpp.init_particles(0, InitFrom.functions)
        with self.assertRaises(RuntimeError):  # level 0 has no coarser level
            cpp.init_fields(0, InitFrom.coarser)
        cpp.init_fields(0, InitFrom.functions)
        with self.assertRaises(RuntimeError):  # level 1 before level 0's moments
            cpp.make_level(1, level1_boxes())
        with self.assertRaises(RuntimeError):  # finish before the moments
            cpp.finish_init()

    def test_particles_set_out_of_their_phase_throw(self):
        self.simulator = ph.Simulator(config(), log_to_file=False).setup().initialize()
        lvl = self.simulator.data_wrangler().getHybridPatchLevel(0)
        pid, layout = next(iter(lvl.getLayouts().items()))
        with self.assertRaises(RuntimeError):
            lvl.setParticles("protons", {pid: self.simulator.cpp_lib.make_particles(layout)})

    def test_layouts_outlive_their_simulator(self):
        """getLayouts' layouts own their tiling: particles made on them after the simulator"""
        self.simulator = ph.Simulator(config(), log_to_file=False).setup().initialize()
        module = self.simulator.cpp_lib
        layouts = self.simulator.data_wrangler().getHybridPatchLevel(0).getLayouts()
        self.simulator.reset()
        self.simulator = None
        gc.collect()
        for layout in layouts.values():
            cell = list(layout.lower)
            particles = pp.from_arrays(
                module, layout, [1.0], [cell], [[0.5] * NDIM], [[0.1, 0.2, 0.3]]
            )
            weights = np.asarray(particles.components()["weight"], dtype=float)
            self.assertEqual(int((weights > 0).sum()), 1)


if __name__ == "__main__":
    unittest.main()
