"""python's step hooks (Simulator.advance_with, doc/simulator/step_hooks.md): hooks running every op
as it comes are advance(), the same bits; the ops come in damn's order; an op a hook never runs, or
runs twice, raises; a level's clusters hold its patches once

    mpirun -n 3 python3 -m tst.plamn.python.test_step_hooks   (phlop: --tags mpi)
"""

import unittest

import numpy as np

import plamn.backend.phare as ph
from test_work_modes import STEPS, config, state


class Immediate:
    """every op run as it comes, its name and level kept"""

    def __init__(self):
        self.ops = []

    def __getattr__(self, name):
        if name not in OPS:
            raise AttributeError(name)

        def hook(ln, *args):
            self.ops.append((name, ln))
            args[-1]()

        return hook


OPS = (
    "advance",
    "prepare_step",
    "first_step",
    "last_step",
    "synchronize",
    "after_step",
)


class StepHooksTest(unittest.TestCase):
    def run_(self, step):
        simulator = (
            ph.Simulator(config("whole_patch"), log_to_file=False).setup().initialize()
        )
        try:
            for _ in range(STEPS):
                step(simulator.cpp_sim)
            return state(simulator)
        finally:
            simulator.reset()

    def test_running_every_op_as_it_comes_is_advance(self):
        ph.startMPI()
        plain = self.run_(lambda cpp: cpp.advance())
        hooks = Immediate()
        hooked = self.run_(lambda cpp: cpp.advance_with(hooks))
        self.assertEqual(sorted(plain), sorted(hooked))
        for k in plain:
            np.testing.assert_array_equal(plain[k], hooked[k], err_msg=k)
        # a step: level 0, then level 1's substeps within it, synchronized onto level 0
        step = hooks.ops[: len(hooks.ops) // STEPS]
        self.assertEqual(step[:2], [("prepare_step", 0), ("advance", 0)])
        self.assertIn(("first_step", 1), step)
        self.assertLess(step.index(("first_step", 1)), step.index(("synchronize", 1)))
        self.assertEqual(sum(op == ("advance", 1) for op in step), 4)  # time ratio 2^2

    def test_an_op_not_run_or_run_twice_raises(self):
        ph.startMPI()

        class Skips:
            def advance(self, ln, step, run):
                if ln == 0:
                    run()

        class Twice:
            def last_step(self, ln, run):
                run()
                run()

        for hooks in (Skips(), Twice()):
            simulator = (
                ph.Simulator(config("whole_patch"), log_to_file=False)
                .setup()
                .initialize()
            )
            try:
                with self.assertRaises(RuntimeError):
                    simulator.cpp_sim.advance_with(hooks)
            finally:
                simulator.reset()

    def test_a_levels_clusters_hold_its_patches_once(self):
        ph.startMPI()
        simulator = (
            ph.Simulator(config("whole_patch"), log_to_file=False).setup().initialize()
        )
        try:
            cpp = simulator.cpp_sim
            for ln in range(cpp.n_levels()):
                patches = sorted(i for c in cpp.clusters(ln) for i in c)
                self.assertEqual(patches, list(range(len(patches))))
        finally:
            simulator.reset()


if __name__ == "__main__":
    unittest.main()
