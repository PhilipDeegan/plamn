"""options that were environment variables, now the input's: Simulation(regridding=ph.regridding(...)),
Simulation(time_ratio=..., init_sync=...) (doc/simulator/knobs.md)

    python3 -m tst.plamn.python.test_input_options
"""

import unittest

import alfven1d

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

    def test_tuning_knob_refusals(self):
        for bad in (
            dict(chunk_border=float("inf")),
            dict(chunk_border=float("nan")),
            dict(over_alloc=float("nan")),
            dict(over_alloc=-0.1),
            dict(stream_threads=0),
            dict(gpu_tile_deposit="shared"),
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                ph.tuning(**bad)
        spec = ph.tuning(over_alloc=0.1, chunk_border=2)
        self.assertEqual((spec.over_alloc, spec.chunk_border), (0.1, 2))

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

    def test_keyword_refusals(self):
        ph.startMPI()
        for bad in (dict(time_ratio=0), dict(time_ratio=1.5), dict(init_sync=1)):
            with self.assertRaises(ValueError, msg=str(bad)):
                simulator(**bad)


if __name__ == "__main__":
    unittest.main()
