"""python's step hooks (Simulator.advance_with, doc/simulator/step_hooks.md): hooks running every op
as it comes are advance(), the same bits; the ops come in damn's order; an op a hook never runs, or
runs twice, raises; a level's clusters hold its patches once. A hybrid level's stages run from
python (run(stages=fn)) in order, its clusters in any order within a stage, are advance(); out of
order, or left undone, they raise

    mpirun -n 3 python3 -m tst.plamn.python.test_step_hooks   (phlop: --tags mpi)
"""

import os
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
    ahead as far as their neighbours let them (skew: how far apart the clusters got);
    coupled_first: greedy, the clusters the finer level reads first (behind: the stages the
    others had left when those were done)"""

    def __init__(self, greedy=False, coupled_first=False):
        self.greedy = greedy or coupled_first
        self.coupled_first = coupled_first
        self.skew = 0
        self.behind = 0

    def advance(self, ln, step, run):
        def stages(s):
            if not s.held:
                return Staged().advance(ln, step, lambda stages: stages(s))
            if not self.greedy:
                for k in s.stages:
                    for c in range(s.clusters):
                        s.compute(k, c)
                return
            n = len(s.stages)
            at = [0] * s.clusters
            order = list(range(s.clusters))
            if self.coupled_first:
                order.sort(key=lambda c: not s.coupled[c])
            # a schedule that never goes on fails, it does not hang
            limit = time.monotonic() + 600
            while min(at, default=n) < n:
                # the first cluster that can go on, one stage
                for c in order:
                    if at[c] < n and s.ready(s.stages[at[c]], c):
                        s.compute(s.stages[at[c]], c)
                        at[c] += 1
                        self.skew = max(self.skew, max(at) - min(at))
                        coupled = [a for a, k in zip(at, s.coupled) if k]
                        if coupled and min(coupled) == n and not self.behind:
                            self.behind = n - min(at)
                        break
                else:
                    # other ranks' messages to come: ready polls for them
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
                t0 = simulator.cpp_sim.currentTime()
                with self.assertRaises(RuntimeError):
                    simulator.cpp_sim.advance_with(hooks)
                # refused before the stepper moved its time on
                self.assertEqual(simulator.cpp_sim.currentTime(), t0)
            finally:
                simulator.reset()

    def test_an_advance_within_a_step_raises(self):
        """a hook's advance() on its own simulator raises (it would take the step's stages)"""
        ph.startMPI()
        simulator = (
            ph.Simulator(cs.config(None, refinement_boxes=cs.FIXED), log_to_file=False)
            .setup()
            .initialize()
        )
        cpp = simulator.cpp_sim

        class Nested:
            def advance(self, ln, step, run):
                if ln == 0:
                    cpp.advance()
                run()

        try:
            with self.assertRaises(RuntimeError):
                cpp.advance_with(Nested())
        finally:
            simulator.reset()

    def test_a_run_kept_past_a_failed_step_raises(self):
        """a step ended by a throw: the runs its hooks kept refuse after it"""
        ph.startMPI()
        simulator = (
            ph.Simulator(cs.config(None, refinement_boxes=cs.FIXED), log_to_file=False)
            .setup()
            .initialize()
        )
        kept = []

        class Fails:
            def prepare_step(self, ln, t, run):
                kept.append(run)
                raise KeyError("a hook's failure")

        try:
            with self.assertRaises(KeyError):
                simulator.cpp_sim.advance_with(Fails())
            with self.assertRaisesRegex(RuntimeError, "after its step"):
                kept[0]()
        finally:
            simulator.reset()

    def test_clusters_refused_where_the_push_settles(self):
        """SoAChunkedWinTS on the host settles after its push on one tile graph: no clusters"""
        ph.startMPI()
        layout = os.environ.get("PLAMN_TEST_LAYOUT")
        os.environ["PLAMN_TEST_LAYOUT"] = "SoAChunkedWinTS"
        try:
            sim = cs.config(cs.CLUSTERS["blocks1"](), refinement_boxes=cs.FIXED,
                            work_mode=ph.work_mode(clusters=True))
            simulator = ph.Simulator(sim, log_to_file=False)
            try:
                simulator.setup()
            except (ImportError, RuntimeError, ValueError) as e:  # pyphare's: the cause ours
                cause = e.__cause__ or e
                if isinstance(cause, ImportError):
                    self.skipTest("no SoAChunkedWinTS module built")
                self.assertIn("settle", str(cause))
            else:
                self.fail("clusters with SoAChunkedWinTS set up")
            finally:
                simulator.reset()
        finally:
            if layout is None:
                os.environ.pop("PLAMN_TEST_LAYOUT")
            else:
                os.environ["PLAMN_TEST_LAYOUT"] = layout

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

    def test_coupled_clusters_first(self):
        """the clusters level 1 reads (a box over L0's 4 central patches) first, the others as
        late as their neighbours let them: advance() over the same clusters"""
        ph.startMPI()
        boxes = {"L0": {"B0": [(15, 15), (19, 19)]}}
        by_cluster = dict(refinement_boxes=boxes, work_mode=ph.work_mode(clusters=True))
        blocks = ph.clusters(mode="blocks", side=1)

        def run(step):
            simulator = (
                ph.Simulator(cs.config(blocks, **by_cluster), log_to_file=False)
                .setup()
                .initialize()
            )
            try:
                coupled = list(simulator.cpp_sim.coupled(0))
                for _ in range(cs.STEPS):
                    step(simulator.cpp_sim)
                return coupled, state(simulator)
            finally:
                simulator.reset()

        coupled, plain = run(lambda cpp: cpp.advance())
        hooks = Held(coupled_first=True)
        _, first = run(lambda cpp: cpp.advance_with(hooks))
        self.assertSame(plain, first, "coupled first")
        # one rank: L0's 16 patches in rows, the central 4 coupled
        if plamn.etc.mpi_size() == 1:
            self.assertEqual(coupled, [0] * 5 + [1, 1, 0, 0, 1, 1] + [0] * 5)
            self.assertGreater(hooks.behind, 0, "the others never left behind")

    def test_coupling_clusters_split_by_the_finer_level(self):
        """mode coupling: L0's patches level 1 reads (the central 4 under its box, margin 0), then
        the rest; the default margin (a phase: 6 stages, 6 or 12 cells) takes every patch of this
        40x40 level; the finest level one cluster at most (none finer)"""
        ph.startMPI()
        boxes = {"L0": {"B0": [(15, 15), (19, 19)]}}
        for margin, first in ((0, [5, 6, 9, 10]), (None, list(range(16)))):
            simulator = (
                ph.Simulator(
                    cs.config(
                        ph.clusters(mode="coupling", margin=margin), refinement_boxes=boxes
                    ),
                    log_to_file=False,
                )
                .setup()
                .initialize()
            )
            try:
                cpp = simulator.cpp_sim
                clusters, coupled = cpp.clusters(0), list(cpp.coupled(0))
                n = sum(map(len, clusters))
                self.assertEqual(sorted(i for c in clusters for i in c), list(range(n)))
                self.assertLessEqual(len(clusters), 2)
                # none on a rank without L1 patches
                self.assertLessEqual(len(cpp.clusters(1)), 1)
                if plamn.etc.mpi_size() == 1:
                    self.assertEqual(sorted(clusters[0]), first, f"margin {margin}")
                    self.assertEqual(coupled, [1, 0][: len(clusters)], f"margin {margin}")
            finally:
                simulator.reset()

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
