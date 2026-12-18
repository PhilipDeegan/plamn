"""python's step hooks (Simulator.advance_with, doc/simulator/step_hooks.md): hooks running every op
as it comes are advance(), the same bits; the ops come in damn's order; an op a hook never runs, or
runs twice, raises; a level's clusters hold its patches once. A hybrid level's stages run from
python (run(stages=fn)) in order, its clusters in any order within a stage, are advance(); out of
order, or left undone, they raise

    mpirun -n 3 python3 -m tst.plamn.python.test_step_hooks   (phlop: --tags mpi)
"""

import time
import unittest

import numpy as np
import test_cluster_sets as cs
from test_work_modes import state

import plamn.backend.phare as ph
import plamn.etc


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


class Staged:
    """every level's advance by its stages, each stage's clusters in order (reverse: backwards)"""

    def __init__(self, reverse=False):
        self.reverse = reverse

    def advance(self, ln, step, run):
        def stages(s):
            clusters = range(s.clusters)
            for k in s.stages:
                for c in reversed(clusters) if self.reverse else clusters:
                    s.compute(k, c)
                s.exchange(k)

        run(stages=stages)


class Held:
    """every level's advance by its stages without their copies (held: done as the clusters go):
    stage after stage, or greedy: always the lowest cluster that can go on, so the first ones run
    ahead as far as their neighbours let them (skew: how far apart the clusters got)"""

    def __init__(self, greedy=False):
        self.greedy = greedy
        self.skew = 0

    def advance(self, ln, step, run):
        def stages(s):
            if not s.held:
                return Staged().advance(ln, step, lambda stages: stages(s))
            if not self.greedy:
                for k in s.stages:
                    for c in range(s.clusters):
                        s.compute(k, c)
                return
            at = [0] * s.clusters
            limit = (
                time.monotonic() + 600
            )  # a schedule that never goes on: fails, not hangs
            while min(at, default=len(s.stages)) < len(s.stages):
                for c in range(
                    s.clusters
                ):  # the lowest cluster that can go on, one stage
                    if at[c] < len(s.stages) and s.ready(s.stages[at[c]], c):
                        s.compute(s.stages[at[c]], c)
                        at[c] += 1
                        self.skew = max(self.skew, max(at) - min(at))
                        break
                else:  # other ranks' messages to come: ready polls for them
                    if time.monotonic() > limit:
                        raise RuntimeError("held stages: no cluster can go on")

        run(stages=stages)


def run_cs(step, clusters, **kwargs):
    """test_cluster_sets's run, each step by step(cpp)"""
    simulator = (
        ph.Simulator(
            cs.config(clusters, refinement_boxes=cs.FIXED, **kwargs), log_to_file=False
        )
        .setup()
        .initialize()
    )
    try:
        for _ in range(cs.STEPS):
            step(simulator.cpp_sim)
        return state(simulator)
    finally:
        simulator.reset()


class StepHooksTest(unittest.TestCase):
    def assertSame(self, a, b, name=""):
        self.assertEqual(sorted(a), sorted(b), name)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k], err_msg=f"{name} {k}")

    def run_(self, step):
        simulator = (
            ph.Simulator(cs.config(None, refinement_boxes=cs.FIXED), log_to_file=False)
            .setup()
            .initialize()
        )
        try:
            for _ in range(cs.STEPS):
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
        step = hooks.ops[: len(hooks.ops) // cs.STEPS]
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
                ph.Simulator(
                    cs.config(None, refinement_boxes=cs.FIXED), log_to_file=False
                )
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
            ph.Simulator(cs.config(None, refinement_boxes=cs.FIXED), log_to_file=False)
            .setup()
            .initialize()
        )
        try:
            cpp = simulator.cpp_sim
            for ln in range(cpp.n_levels()):
                patches = sorted(i for c in cpp.clusters(ln) for i in c)
                self.assertEqual(patches, list(range(len(patches))))
        finally:
            simulator.reset()

    def test_stages_in_order_are_advance(self):
        ph.startMPI()
        plain = run_cs(lambda cpp: cpp.advance(), None)
        self.assertSame(
            plain, run_cs(lambda cpp: cpp.advance_with(Staged()), None), "level"
        )
        by_cluster = dict(work_mode=ph.work_mode(clusters=True))
        blocks = ph.clusters(mode="blocks", side=1)
        cs.assert_close(self, plain, run_cs(lambda cpp: cpp.advance(), blocks), "sets")
        plain = run_cs(
            lambda cpp: cpp.advance(), blocks, **by_cluster
        )  # their storage too
        for reverse in (False, True):
            hooks = Staged(reverse)
            staged = run_cs(
                lambda cpp, hooks=hooks: cpp.advance_with(hooks),
                blocks,
                **by_cluster,
            )
            self.assertSame(plain, staged, f"clusters reverse={reverse}")

    def test_held_stages_are_advance(self):
        ph.startMPI()
        by_cluster = dict(work_mode=ph.work_mode(clusters=True))
        blocks = ph.clusters(mode="blocks", side=1)
        plain = run_cs(lambda cpp: cpp.advance(), blocks, **by_cluster)
        for g in (False, True):
            hooks = Held(greedy=g)
            held = run_cs(
                lambda cpp, hooks=hooks: cpp.advance_with(hooks),
                blocks,
                **by_cluster,
            )
            self.assertSame(plain, held, f"held greedy={g}")
            # over ranks the skew depends on how each rank's clusters lie
            if g and plamn.etc.mpi_size() == 1:
                self.assertGreater(hooks.skew, 1, "greedy: the clusters never apart")

    def test_stages_out_of_order_raise(self):
        ph.startMPI()

        def early(s):  # a cluster's second stage before its first
            s.compute(0, 0)
            s.compute(1, s.clusters - 1)

        def partial(s):  # a copy before every cluster's stage
            s.compute(0, 0)
            s.exchange(0)

        def unfinished(s):  # the step left undone
            s.compute(0, 0)

        class Hooks:
            def __init__(self, stages):
                self.stages = stages

            def advance(self, ln, step, run):
                run(stages=self.stages)

        for stages in (early, partial, unfinished):
            with self.subTest(stages.__name__), self.assertRaises(RuntimeError):
                run_cs(
                    lambda cpp, stages=stages: cpp.advance_with(Hooks(stages)),
                    ph.clusters(mode="blocks", side=1),
                    work_mode=ph.work_mode(clusters=True),
                )


if __name__ == "__main__":
    unittest.main()
