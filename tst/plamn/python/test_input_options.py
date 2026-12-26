"""options that were environment variables, now the input's: Simulation(regridding=ph.regridding(...)),
Simulation(time_ratio=..., init_sync=...) (doc/simulator/knobs.md)

    python3 -m tst.plamn.python.test_input_options
"""

import unittest

import alfven1d
import mhd_tube

import plamn.backend.phare as ph


def simulator(**options):
    """alfven1d's input with options set on the Simulation, set up"""
    ph.global_vars.sim = None
    ph.clearDict()
    sim = alfven1d.config(cells=20, time_step_nbr=1, final_time=0.01, patch=10)
    for k, v in options.items():
        setattr(sim, k, v)
    return ph.Simulator(sim, log_to_file=False).setup()


class InputOptionsTest(unittest.TestCase):
    def test_regridding_knob_refusals(self):
        for bad in (
            dict(mode="sometimes"),
            dict(pretag=1),
            dict(hybrid_denoise=-1),
            dict(mhd_denoise=True),
            dict(denoise=2),  # not one of its parameters
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                ph.regridding(**bad)
        spec = ph.regridding(mode="auto", pretag=True)
        self.assertEqual((spec.mode, spec.pretag, spec.hybrid_denoise), ("auto", True, None))

    def test_time_ratio_from_the_input(self):
        ph.startMPI()
        default = simulator()
        try:
            self.assertEqual(default.cpp_sim.time_ratio(), 4)  # the refinement ratio squared
        finally:
            default.reset()
        given = simulator(time_ratio=2, init_sync=False, regridding=ph.regridding(mode="high"))
        try:
            self.assertEqual(given.cpp_sim.time_ratio(), 2)
        finally:
            given.reset()

    def test_time_ratio_per_level(self):
        """level 1's steps in level 0's: r between MHD levels without Hall (dt ~ dx), r^2 with
        Hall (whistlers), as PHARE's getMaxFinerLevelDt (PHARE #1658); hybrid levels r^2 above"""
        ph.startMPI()
        for hall, expect in ((False, 2), (True, 4)):
            ph.global_vars.sim = None
            ph.clearDict()
            sim = mhd_tube.config(
                cells=40,
                time_step_nbr=1,
                time_step=0.01,
                largest_patch_size=20,
                hall=hall,
                refinement_boxes={"L0": {"B0": [(10,), (29,)]}},
            )
            simulator = ph.Simulator(sim, log_to_file=False).setup()
            try:
                self.assertEqual(simulator.cpp_sim.time_ratio(1), expect, f"hall {hall}")
            finally:
                simulator.reset()

    def test_keyword_refusals(self):
        ph.startMPI()
        for bad in (dict(time_ratio=0), dict(time_ratio=1.5), dict(init_sync=1)):
            with self.assertRaises(ValueError, msg=str(bad)):
                simulator(**bad)


if __name__ == "__main__":
    unittest.main()
