"""under resistivity the ions feel the reaction of the friction on the electrons (E - eta J), not
+eta J: the energy of the ions and B (Te = 0) then only falls (-eta J^2), where pushed with +eta J
a 1D Alfven wave at k d_i = 0.4, eta = 1 gains energy once its damped part is gone (from t ~ 5)
and grows past its start: doc/core/numerics/ion_friction.md

from the plamn root, with the py_sim module built:
    PYTHONPATH=.:$PHARE/pyphare:tst/plamn/python python3 -m phlop.run.test_cases -i tst
"""

import os
import unittest

import alfven1d
import numpy as np

import plamn.backend.phare as ph

CELLS = 100
K = 0.4  # the wave's k d_i
ETA = 1.0
DT = 0.005  # under the diffusive limit dx^2 / (2 eta) = 0.012
STEPS = 4000
SAMPLES = 20
# the particle layout (its module built): PLAMN_TEST_LAYOUT, AoSMapped by default (AoSCMTS: tiled)
LAYOUT = os.environ.get("PLAMN_TEST_LAYOUT", "AoSMapped")


def run():
    """the ions' and B's energy and By's amplitude at the wave's k, SAMPLES + 1 times"""
    ph.global_vars.sim = None
    ph.clearDict()
    dl = 2 * np.pi / (K * CELLS)
    sim = alfven1d.config(cells=CELLS, time_step_nbr=STEPS, final_time=STEPS * DT, dl=dl,
                          resistivity=ETA, layout=LAYOUT)
    simulator = ph.Simulator(sim, log_to_file=False).setup().initialize()
    cpp = simulator.cpp_sim
    x = np.arange(CELLS) + 0.5  # By is dual in x
    k = 2 * np.pi / CELLS

    def sample():
        by = np.asarray(cpp.all_domain_values("EM_B_y"))
        amplitude = np.hypot((by * np.cos(k * x)).sum(), (by * np.sin(k * x)).sum()) * 2 / CELLS
        return cpp.composite_totals()[0][4], amplitude

    out = [sample()]
    for step in range(1, STEPS + 1):
        simulator.advance()
        if step % (STEPS // SAMPLES) == 0:
            out.append(sample())
    simulator.reset()
    return np.asarray(out).T


class IonFrictionTest(unittest.TestCase):
    def test_a_resistive_alfven_wave_loses_energy(self):
        energy, amplitude = run()
        self.assertTrue(np.isfinite(energy).all() and np.isfinite(amplitude).all())
        gains = np.diff(energy)
        self.assertLess(gains.max(), 1e-6, gains)  # +eta J: up to +8e-4 a sample
        self.assertLessEqual(amplitude.max(), amplitude[0], amplitude)  # +eta J: 1.28 x

    def tearDown(self):
        ph.clearDict()


if __name__ == "__main__":
    unittest.main()
