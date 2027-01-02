"""MHD under hybrid (AMR/max_mhd_level): a uniform plasma at rest, level 0 MHD, level 1 hybrid
over part of it. Nothing should happen: level 1's particles (spawned from MHD's state) keep the
uniform density as they cross its border. Against high ppc reference samples of it and of the same
with hybrid on both levels (etc/bench/coupling/ref/uniform.json, made by
etc/bench/coupling/uniform.py): statistical, over seeds, the edge nodes and the interior apart.
Coupled runs are plamn's own (no pyphare has coupling): plamn/__init__.py's coupled input.

needs py_etc, the 1D hybrid module and the coupled one built
(./mkn.py --dim 1, ./mkn.py --coupled --dim 1), then from the plamn root:
    PYTHONPATH=.:$PHARE/pyphare:tst/plamn/python python3 -m phlop.run.test_cases -i tst
"""

import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

import plamn.backend.phare as ph

CELLS = 64
DX = 0.2
DT = 0.001
STEPS = 300
PPC = 50
TE = 0.5  # isothermal electrons: Pi = P - Te n = 0.5, vth = sqrt(0.5)
SEEDS = (1, 2, 3, 4, 5, 6, 7, 8)
EDGE = 4  # level 1's nodes at each end, next to the MHD level
SAMPLES = (100, 200, 300)
RESTART_STEP, RESTART_RUN = 4, 12  # test_a_restart_continues_as_the_run's
RESTART_COUPLINGS = (None, {"mode": "sync"}, {"mode": "reflux"}, {"mode": "sync_and_reflux"})  # the steps level 1 is sampled at (etc/bench/coupling/uniform.py)
FINE_CELLS = 40  # level 1 over level 0's cells 20 to 39
# high ppc samples of both setups (etc/bench/coupling/uniform.py)
REF = Path(__file__).resolve().parents[3] / "etc" / "bench" / "coupling" / "ref" / "uniform.json"


ORDER_2_MODULE = "plamn.plamn_cpp_1_2_2_AoSMapped_CPU_Linear_VanLeer_Rusanov"
ORDERS = (1, 2)  # test_level_ghost_moments_are_mhds' interpolation orders
FINE_LOW, FINE_UP = 40, 80  # level 1's domain nodes (over level 0's cells 20 to 39)


def const(v):
    return lambda x: v + 0.0 * x


def simulation(coupled, seed, ppc=PPC, state=None, **extra):
    """the input: level 0 MHD and level 1 hybrid (coupled), else hybrid on both; state: MHD's
    initial functions in place of the uniform plasma at rest's (coupled); extra: more Simulation
    arguments"""
    ph.global_vars.sim = None
    ph.clearDict()
    common = dict(
        time_step=DT,
        time_step_nbr=STEPS,
        cells=(CELLS,),
        dl=(DX,),
        largest_patch_size=32,
        refinement_boxes={"L0": {"B0": [(20,), (39,)]}},
        hyper_resistivity=0.0,
        resistivity=0.0,
        eta=0.0,
        nu=0.0,
        gamma=5.0 / 3.0,
        hall=False,
        **extra,
    )
    species = {"charge": 1, "mass": 1, "nbr_part_per_cell": ppc, "init": {"seed": seed}}
    if coupled:
        ph.Simulation(
            **common,
            max_mhd_level=1,
            reconstruction="Linear",
            limiter="VanLeer",
            riemann="Rusanov",
            mhd_timestepper="TVDRK2",
            model_options=["MHDModel", "HybridModel"],
        )
        uniform = dict(
            density=const(1.0), vx=const(0.0), vy=const(0.0), vz=const(0.0),
            bx=const(1.0), by=const(0.0), bz=const(0.0), p=const(1.0),
        )
        ph.MHDModel(**{**uniform, **(state or {})}, protons=species)
    else:
        ph.Simulation(**common)
        vth = const((1.0 - TE) ** 0.5)
        ph.MaxwellianFluidModel(
            bx=const(1.0), by=const(0.0), bz=const(0.0),
            protons={
                **species,
                "density": const(1.0),
                **{f"vbulk{k}": const(0.0) for k in "xyz"},
                **{f"vth{k}": vth for k in "xyz"},
            },
        )
    ph.ElectronModel(closure="isothermal", Te=TE)


def level_ghost_moments(order, steps=3):
    """the coupled run at interpolation order, after steps: level 1's ion charge density and
    charge flux x on the level ghost nodes its fields' ghost width reaches, less the outermost
    (cells around them past the ghost box), and its density inside, of this rank's patches"""
    simulation(True, SEEDS[0], interp_order=order)
    simulator = ph.Simulator(ph.global_vars.sim, log_to_file=False).setup().initialize()
    for _ in range(steps):
        simulator.advance()
    dw = simulator.data_wrangler().cpp
    level = dw.getHybridPatchLevel(1)
    ghosts, inside = {"n": [], "Fx": []}, []
    for name, data in (("n", level.getNi()), ("Fx", level.getChargeFlux("x"))):
        for p in data:
            lo, up, g = int(p.lower[0]), int(p.upper[0]), int(p.nGhosts)
            v = np.asarray(p.data)
            beyond = [*range(lo - g + 1, lo), *range(up + 2, up + 1 + g)]
            ghosts[name] += [float(v[g + k - lo]) for k in beyond if k < FINE_LOW or k > FINE_UP]
            if name == "n":
                inside += list(v[g : g + up - lo + 2])
    simulator.reset()
    return ghosts, inside


def run(coupled, seed, ppc=PPC):
    """level 1 at the end and at SAMPLES: its particle count, density per node"""
    simulation(coupled, seed, ppc)
    simulator = ph.Simulator(ph.global_vars.sim, log_to_file=False).setup().initialize()
    cpp = simulator.cpp_sim
    samples = {}
    for step in range(1, STEPS + 1):
        simulator.advance()
        if step in SAMPLES:
            samples[step] = {
                "count": cpp.particle_count(1),
                "density": np.asarray(cpp.level_values("protons_density", 1)),
            }
    out = {
        "samples": samples,
        "count": cpp.particle_count(1),
        "density": np.asarray(cpp.level_values("protons_density", 1)),
        "bx": np.asarray(cpp.level_values("EM_B_x", 1)),
        "time": cpp.currentTime(),
    }
    if coupled:
        out["rho0"] = np.asarray(cpp.level_values("rho", 0))
    simulator.reset()
    return out


class CoupledUniformTest(unittest.TestCase):
    def test_hybrid_over_mhd_matches_the_reference(self):
        ref = json.loads(REF.read_text())
        coupled = [run(True, s) for s in SEEDS]

        for c in coupled:
            self.assertAlmostEqual(c["time"], STEPS * DT)
            # B stays the uniform field; MHD is not fed back yet (no hybrid -> MHD sync)
            np.testing.assert_array_equal(c["bx"], 1.0)
            np.testing.assert_array_equal(c["rho0"], 1.0)
            self.assertTrue(np.isfinite(c["density"]).all())

        for step in SAMPLES:
            href, cref = ref["hybrid"][str(step)], ref["coupled"][str(step)]
            truth = np.asarray(href["density"])  # hybrid on both levels, high ppc
            # the reference itself: coupled and hybrid within its (small) noise
            self.assertLess(np.sqrt(np.mean((np.asarray(cref["density"]) - truth) ** 2)), 0.005)
            self.assertLess(abs(cref["count"] - href["count"]) / href["count"], 1e-4)

            # this build's coupled runs: the count, the edge nodes (next to MHD) and the interior
            #  against the reference, within the seeds' spread
            n = len(SEEDS)
            per_seed = {
                "count": [c["samples"][step]["count"] for c in coupled],
                "edges": [np.r_[c["samples"][step]["density"][:EDGE],
                                c["samples"][step]["density"][-EDGE:]].mean() for c in coupled],
                "interior": [c["samples"][step]["density"][EDGE:-EDGE].mean() for c in coupled],
            }
            expected = {
                "count": href["count"] * PPC / ref["ppc"],
                "edges": np.r_[truth[:EDGE], truth[-EDGE:]].mean(),
                "interior": truth[EDGE:-EDGE].mean(),
            }
            for name, values in per_seed.items():
                values = np.asarray(values, dtype=float)
                sigma = values.std(ddof=1) / np.sqrt(n)
                self.assertLess(abs(values.mean() - expected[name]), 3 * sigma,
                                f"step {step} {name}: {values} vs {expected[name]}")

    def test_decoupled_level_0_patches_are_one_class_each(self):
        """decoupling: the MHD level 0 chopped with level 1's boxes known (refinement boxes),
        each of its patches all coupled, all edge or all decoupled cells (classed cell by cell)"""
        from plamn import plamn_etc

        band, edge = 3, 2
        simulation(True, SEEDS[0], decoupling=ph.decoupling(mode="band", band=band, edge=edge))
        simulator = ph.Simulator(ph.global_vars.sim, log_to_file=False).setup().initialize()
        cpp = simulator.cpp_sim
        coarse, fine = cpp.all_patch_boxes(0), cpp.all_patch_boxes(1)
        simulator.reset()
        cells = [([c], [c]) for c in range(CELLS)]
        classes = plamn_etc.coupling_1(
            [0], [CELLS - 1], [True], 2,
            [[(lo, up, 0) for lo, up in cells], [(lo, up, 0) for lo, up in fine]], band, edge,
        )[0]
        seen = set()
        for lo, up in coarse:
            got = set(classes[lo[0] : up[0] + 1])
            self.assertEqual(len(got), 1, (lo, up, got))
            seen |= got
        self.assertEqual(seen, {"coupled", "edge", "decoupled"})

    def test_level_ghost_moments_are_mhds(self):
        """level 1's ion charge density and flux on its level ghost nodes, which Ohm reads one
        beyond the level, are MHD's (uniform, at rest: 1 and 0), not its level ghost particles'
        partial deposits (the interior's keep their noise); at order 2 too with the coupled module
        at order 2 (./mkn.py --coupled --dim 1 --interp 2), skipped without it"""
        from plamn import plamn_etc

        for order in ORDERS:
            with self.subTest(order=order):
                if order > 1 and importlib.util.find_spec(ORDER_2_MODULE) is None:
                    self.skipTest(f"no {ORDER_2_MODULE}")
                ghosts, inside = level_ghost_moments(order)
                for name, values in ghosts.items():  # some rank holds level 1's ends
                    self.assertGreater(plamn_etc.mpi_max(len(values)), 0, name)
                for name, values in ghosts.items():
                    np.testing.assert_allclose(values, 1.0 if name == "n" else 0.0, atol=1e-12,
                                               err_msg=name)
                if inside:  # a rank holding level 1 patches
                    self.assertGreater(np.std(inside), 1e-3)

    def test_a_restart_continues_as_the_run(self):
        """a restart of the coupled run at step RESTART_STEP, continued to RESTART_RUN: level
        1's density, particle count and B bit for bit those of the run not stopped (its level
        ghosts and MHD's primitives under it rebuilt from the restored MHD level), without
        feedback and with each (which change MHD's step: the level ghosts and primitives then
        from the corrected state in both runs). A drifting, bent plasma: the
        level ghosts cross into level 1"""
        import plamn

        L = CELLS * DX
        state = dict(
            vx=const(0.3),
            by=lambda x: 0.2 * np.sin(2 * np.pi * x / L),
            density=lambda x: 1.0 + 0.1 * np.cos(2 * np.pi * x / L),
        )
        quantities = ("protons_density", "EM_B_y", "EM_B_z")
        restart_dir = tempfile.mkdtemp(prefix="plamn_coupled_restart_")
        self.addCleanup(shutil.rmtree, restart_dir, True)

        def run_to(steps, coupling, **restart):
            restart_options = dict(dir=restart_dir, mode="overwrite", **restart)
            extra = {"coupling": coupling} if coupling else {}
            simulation(True, SEEDS[0], state=state, restart_options=restart_options, **extra)
            simulator = ph.Simulator(ph.global_vars.sim, log_to_file=False).setup().initialize()
            cpp = simulator.cpp_sim
            while cpp.currentTime() < steps * DT - DT / 2:
                simulator.advance()
            out = {q: np.asarray(cpp.level_values(q, 1)) for q in quantities}
            out["count"] = cpp.particle_count(1)
            simulator.reset()
            return out

        for coupling in RESTART_COUPLINGS:
            with self.subTest(coupling=coupling):
                first = run_to(RESTART_RUN, coupling, timestamps=[RESTART_STEP * DT])
                written = Path(plamn.etc.restart_path_for_time(restart_dir, RESTART_STEP * DT))
                self.assertTrue((written / "restart.h5").exists(), written)
                second = run_to(RESTART_RUN, coupling, restart_time=RESTART_STEP * DT)
                self.assertEqual(first["count"], second["count"])
                for q in quantities:
                    self.assertTrue(np.isfinite(second[q]).all(), q)
                    np.testing.assert_array_equal(first[q], second[q], err_msg=q)

    def tearDown(self):
        ph.clearDict()


if __name__ == "__main__":
    unittest.main()
