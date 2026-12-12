"""The MHD -> hybrid boundary's pieces (simulation/AMR/coupling, coupling_spec.hpp) and the
composite totals measuring it (simulator_budget.hpp, #238): at t = 0 a uniform plasma's totals
are exact (the hybrid level's weights n / ppc: its mass to rounding); the spec's unknown values and
pieces not built yet are refused at setup.

needs py_etc and the coupled 1D module (./mkn.py --coupled --dim 1), then from the plamn root:
    PYTHONPATH=.:$PHARE/pyphare:tst/plamn/python python3 -m phlop.run.test_cases -i tst
"""

import unittest

import numpy as np

import plamn.backend.phare as ph

CELLS = 64
DX = 0.2
LOWER, UPPER = 20, 39  # level 1 over these level 0 cells
TE = 0.5


def const(v):
    return lambda x: v + 0.0 * x


def simulator(coupling=None):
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
        for coupling in ({"feedback": "sync"}, {"area": "everywhere"}, {"band_cells": 0}):
            with self.subTest(coupling=coupling):
                sim = simulator(coupling)
                with self.assertRaises(ValueError):  # pyphare's, from the RuntimeError
                    sim.setup()
                sim.reset()

    def test_spec_accepted(self):
        sim = simulator({"feedback": "none", "area": "band", "band_cells": 2,
                         "momentum": "without_pe", "timing": "end_of_substep"})
        sim.setup().initialize()
        sim.reset()


if __name__ == "__main__":
    unittest.main()
