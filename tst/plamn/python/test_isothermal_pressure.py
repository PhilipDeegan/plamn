"""Isothermal electrons' pressure term in Ohm's law, -Te grad(ln n): a gradient, so it makes no
magnetic field. From B = 0 and V = 0, an uneven density with particle noise, B stays 0 to round-off
over 20 steps while the pressure term drives E. 2D: in 1D the term's curl vanishes whatever its
form. Any number of ranks, e.g.

    mpirun -n 3 python3 -m unittest tst.plamn.python.test_isothermal_pressure   (phlop: --tags mpi)
"""

import unittest

import numpy as np

import plamn.backend.phare as ph

steps = 20


def simulator():
    ph.global_vars.sim = None
    ph.clearDict()
    sim = ph.Simulation(
        time_step=0.002,
        time_step_nbr=steps,
        cells=(20, 20),
        dl=(0.25, 0.25),
        resistivity=0.0,
        hyper_resistivity=0.0,
    )

    def zero(x, y):
        return 0.0 * x

    ph.MaxwellianFluidModel(
        bx=zero,
        by=zero,
        bz=zero,
        protons={
            "charge": 1,
            "density": lambda x, y: 1.0 + 0.5 * np.exp(-((x - 2.5) ** 2 + (y - 2.0) ** 2)),
            **{f"vbulk{c}": zero for c in "xyz"},
            **{f"vth{c}": (lambda x, y: 0.3 + 0.0 * x) for c in "xyz"},
            "nbr_part_per_cell": 50,
            "init": {"seed": 1527},
        },
    )
    ph.ElectronModel(closure="isothermal", Te=0.2)
    return ph.Simulator(sim, log_to_file=False).setup().initialize()


def max_abs(cpp, quantity):
    """the largest |value| of its three components on level 0, over every rank"""
    values = [np.asarray(cpp.all_domain_values(f"{quantity}_{c}", 0)) for c in "xyz"]
    for v in values:
        if not np.isfinite(v).all():
            raise ValueError(f"{quantity}: non-finite values")
    return max(float(np.abs(v).max()) for v in values)


class IsothermalPressureTest(unittest.TestCase):
    def test_b_stays_zero(self):
        s = simulator()
        for _ in range(steps):
            s.advance()
        E, B = max_abs(s.cpp_sim, "EM_E"), max_abs(s.cpp_sim, "EM_B")
        s.reset()
        self.assertGreater(E, 0.05)  # the density drives a pressure term
        self.assertLess(B, 1e-12 * E, f"B {B}, E {E}")

    def tearDown(self):
        ph.global_vars.sim = None


if __name__ == "__main__":
    unittest.main()
