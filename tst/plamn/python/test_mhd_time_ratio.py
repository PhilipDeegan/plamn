"""a finer level's substeps per coarser step by its model (hierarchy::time_ratio): r between
MHD levels without Hall (dt ~ dx), r^2 with Hall (whistlers), as PHARE's getMaxFinerLevelDt
(PHARE #1658); the input's time_ratio over both (test_input_options)

    python3 -m tst.plamn.python.test_mhd_time_ratio
"""

import unittest

import mhd_tube

import plamn.backend.phare as ph


class MHDTimeRatioTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
