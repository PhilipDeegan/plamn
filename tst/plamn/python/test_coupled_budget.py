"""The MHD -> hybrid boundary's pieces (simulation/AMR/coupling, coupling_spec.hpp) and the
composite totals measuring it (simulator_budget.hpp, #238): at t = 0 a uniform plasma's totals
are exact (the hybrid level's weights n / ppc: its mass to rounding); the spec's unknown values and
pieces not built yet are refused at setup. The sync: after a coarse step the MHD cells under the
hybrid level hold its state, the cell means of its node moments coarsened (exact, one species of
mass 1: rho the density, rho V the flux); its pressure splits agree at gamma 5 / 3.

needs py_etc and the coupled 1D module (./mkn.py --coupled --dim 1), then from the plamn root:
    PYTHONPATH=.:$PHARE/pyphare:tst/plamn/python python3 -m phlop.run.test_cases -i tst
"""

import unittest

import numpy as np

import plamn.backend.phare as ph
from plamn.amr import level_points_values

CELLS = 64
DX = 0.2
LOWER, UPPER = 20, 39  # level 1 over these level 0 cells
TE = 0.5


def const(v):
    return lambda x: v + 0.0 * x


def simulator(coupling=None, **extra):
    ph.global_vars.sim = None
    ph.clearDict()
    ph.Simulation(
        time_step=0.001,
        time_step_nbr=1,
        cells=(CELLS,),
        dl=(DX,),
        largest_patch_size=32,
        refinement_boxes={"L0": {"B0": [(LOWER,), (UPPER,)]}},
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
        **({"coupling": coupling} if coupling else {}),
        **extra,
    )
    ph.MHDModel(
        density=const(1.0), vx=const(0.5), vy=const(0.0), vz=const(0.0),
        bx=const(1.0), by=const(0.0), bz=const(0.0), p=const(1.0),
        protons={"charge": 1, "mass": 1, "nbr_part_per_cell": 50, "init": {"seed": 1}},
    )
    ph.ElectronModel(closure="isothermal", Te=TE)
    return ph.Simulator(ph.global_vars.sim, log_to_file=False)


class CoupledBudgetTest(unittest.TestCase):
    def test_initial_totals(self):
        sim = simulator().setup().initialize()
        try:
            totals = np.asarray(sim.cpp_sim.composite_totals())
        finally:
            sim.reset()
        coarse = (CELLS - (UPPER - LOWER + 1)) * DX  # level 0's uncovered volume
        fine = (UPPER - LOWER + 1) * DX  # level 1's (2x the cells, half the width)
        # rho, rho V, Etot = P / (gamma - 1) + rho V^2 / 2 + B^2 / 2
        np.testing.assert_allclose(totals[0], [coarse, 0.5 * coarse, 0, 0, 2.125 * coarse],
                                   atol=1e-12)
        self.assertAlmostEqual(totals[1][0], fine, delta=1e-12)
        # sampled velocities: mean drift and energy to the Maxwellian's noise (2000 particles)
        self.assertAlmostEqual(totals[1][1] / fine, 0.5, delta=0.05)
        self.assertAlmostEqual(totals[1][4] / fine, 2.125, delta=0.1)

    def test_spec_refusals(self):
        for coupling in ({"area": "band"}, {"area": "everywhere"}, {"band_cells": 0},
                         {"feedback": "reflux", "reflux": "band_correction"},
                         {"feedback": "reflux", "area": "level", "timing": "substep_average"}):
            with self.subTest(coupling=coupling):
                sim = simulator(coupling)
                with self.assertRaises(ValueError):  # pyphare's, from the RuntimeError
                    sim.setup()
                sim.reset()

    def test_feedback_periodic_only(self):
        open_x = {"xlower": {"type": "open"}, "xupper": {"type": "open"}}
        sim = simulator({"feedback": "sync"}, domain_boundaries=open_x)
        with self.assertRaises(ValueError):  # pyphare's, from the RuntimeError
            sim.setup()
        sim.reset()

    def test_spec_accepted(self):
        sim = simulator({"feedback": "none", "area": "level", "band_cells": 2,
                         "momentum": "without_pe", "timing": "end_of_substep"})
        sim.setup().initialize()
        sim.reset()


    def synced(self, pressure):
        sim = simulator({"feedback": "sync", "pressure": pressure}).setup().initialize()
        try:
            sim.advance()
            cpp = sim.cpp_sim

            def field(name, level):
                points, values = level_points_values(cpp.level_field(name, level))
                return points.ravel(), values

            out = {n: field(n, 0)[1] for n in ("rho", "rhoV_x", "rhoV_y", "Etot")}
            out["cells0"] = field("rho", 0)[0]
            for n in ("sync_rho", "sync_rhoV_x", "sync_rhoV_y", "sync_Etot"):
                out[n] = field(n, 1)[1]
            for n in ("protons_density", "protons_flux_x", "protons_flux_y"):
                out[n] = field(n, 1)[1]
        finally:
            sim.reset()
        return out

    def test_sync(self):
        s = self.synced("trace")
        node_mean = lambda v: (v[:-1] + v[1:]) / 2
        pair_mean = lambda v: (v[0::2] + v[1::2]) / 2
        np.testing.assert_allclose(s["sync_rho"], node_mean(s["protons_density"]), rtol=1e-14)
        for c in "xy":
            sync = s[f"sync_rhoV_{c}"]
            np.testing.assert_allclose(sync, node_mean(s[f"protons_flux_{c}"]), rtol=1e-12,
                                       atol=1e-14)
        covered = (s["cells0"] >= LOWER) & (s["cells0"] <= UPPER)
        for mhd, sync in (("rho", "sync_rho"), ("rhoV_x", "sync_rhoV_x"),
                          ("rhoV_y", "sync_rhoV_y"), ("Etot", "sync_Etot")):
            with self.subTest(mhd=mhd):
                np.testing.assert_allclose(s[mhd][covered], pair_mean(s[sync]), rtol=1e-14,
                                           atol=1e-15)
        # P / (gamma - 1) + rho V^2 / 2 + B^2 / 2: the tensor's trace to the sampling's noise
        self.assertAlmostEqual(np.mean(s["sync_Etot"]), 2.125, delta=0.1)
        # the uncovered cells keep MHD's uniform state
        np.testing.assert_allclose(s["rho"][~covered], 1.0, rtol=1e-12)

    def test_sync_pressure_splits(self):
        trace, three_halves = self.synced("trace"), self.synced("three_halves")
        np.testing.assert_allclose(trace["sync_Etot"], three_halves["sync_Etot"], rtol=1e-13)


    def test_reflux(self):
        for area in ("level", "boundary"):
            with self.subTest(area=area):
                self.reflux(area)

    def reflux(self, area):
        """the MHD step redone from its old state with the hybrid's flux sums under it (area
        boundary: on the level's border faces only, its own elsewhere)"""
        sim = simulator({"feedback": "reflux", "area": area}).setup().initialize()
        try:
            sim.advance()
            cpp = sim.cpp_sim

            def field(name, level):
                points, values = level_points_values(cpp.level_field(name, level))
                return points.ravel(), values

            cells, rho = field("rho", 0)
            _, rho_old = field("rho_old", 0)
            faces, flux = field("F_rho_butcher_x", 0)
            fine_faces, sums = field("reflux_F_rho_x", 1)
        finally:
            sim.reset()
        # periodic: level 0's faces 0 .. CELLS - 1, face i the left of cell i
        by_face = dict(zip(faces, flux))
        right = np.array([by_face[(c + 1) % CELLS] for c in cells])
        left = np.array([by_face[c] for c in cells])
        np.testing.assert_allclose(rho, rho_old - 0.001 / DX * (right - left), rtol=1e-13,
                                   atol=1e-15)
        # the faces under the hybrid level (its border's too) hold its sums, fine face 2 i (area
        #  boundary: the interior's are MHD's own, refined into the sums first)
        by_fine = dict(zip(fine_faces, sums))
        for face in range(LOWER, UPPER + 2):
            self.assertAlmostEqual(by_face[face], by_fine[2 * face], delta=1e-14)
        # the border's: the hybrid's, rho V = 0.5 to one node's noise at 50 ppc (0.49, 0.5 at
        #  2000 ppc)
        for face in (LOWER, UPPER + 1):
            self.assertAlmostEqual(by_fine[2 * face], 0.5, delta=0.3)

if __name__ == "__main__":
    unittest.main()
