"""ElectronModel takes each closure's own options only: a misspelled one is refused, not left to
its default (doc/solver/hybrid/electron/closures.md)

    python3 -m tst.plamn.python.test_electron_model
"""

import unittest

import plamn.backend.phare as ph


def pressure(x):
    return 0.2 + 0.0 * x


# (closure options, the error's text): each refused
REFUSED = (
    (dict(closure="isothermal", te=0.5), "'te' not options of the isothermal closure"),
    (dict(closure="isothermal", Te=0.5, Pe=pressure), "'Pe' not options of the isothermal"),
    (dict(closure="polytropic", Pe=pressure, pe=pressure), "'pe' not options of the polytropic"),
    (dict(closure="polytropic", Pe=pressure, Te=0.5), "'Te' not options of the polytropic"),
    (dict(closure="polytropic", Pe=pressure, gamma=1.4), "the 'gamma' given to Simulation"),
    (dict(closure="polytropic"), "needs the initial electron pressure 'Pe'"),
    (dict(closure="isothermall", Te=0.5), "unknown closure 'isothermall'"),
    (dict(Te=0.5), "unknown closure None"),
)


class ElectronModelTest(unittest.TestCase):
    def setUp(self):
        ph.global_vars.sim = None
        ph.clearDict()
        self.sim = ph.Simulation(time_step=0.001, final_time=0.001, cells=20, dl=0.1)

    def test_isothermal_takes_Te(self):
        ph.ElectronModel(closure="isothermal", Te=0.5)
        self.assertEqual(self.sim.electrons.closure.Te, 0.5)

    def test_isothermal_Te_defaults(self):
        ph.ElectronModel(closure="isothermal")
        self.assertEqual(self.sim.electrons.closure.Te, 0.1)

    def test_polytropic_takes_Pe(self):
        ph.ElectronModel(closure="polytropic", Pe=pressure)
        self.assertIs(self.sim.electrons.closure.Pe, pressure)

    def test_other_options_are_refused(self):
        for options, message in REFUSED:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                ph.ElectronModel(**options)
            self.assertIsNone(self.sim.electrons, msg=str(options))


if __name__ == "__main__":
    unittest.main()
