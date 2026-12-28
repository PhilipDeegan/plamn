"""a level's data in a sets object per cluster (simulation/clusters all, blocks) is the same run as
in one for the level (no clusters): every rank's fields, ion density and particles after the
steps the same bits, a tagging run's regrids putting its new patches in their cluster's sets.
So is a hybrid level's step a cluster at a time between the level's copies
(work_mode(clusters=True)). The layout: PLAMN_TEST_LAYOUT (default AoSMapped; AoSCMTS: tiled),
the allocator PLAMN_TEST_ALLOCATOR (default CPU; GPU_UNIFIED: the device), the dimension
PLAMN_TEST_DIM (default 2; 1: the same boxes along x)

    mpirun -n 3 python3 -m tst.plamn.python.test_cluster_sets   (phlop: --tags mpi)
"""

import os
import unittest

import numpy as np

import plamn.backend.phare as ph
import plamn.etc
from tst.plamn.python.test_work_modes import state

NDIM = int(os.environ.get("PLAMN_TEST_DIM", "2"))


def nd(v):
    """v along every axis"""
    return (v,) * NDIM


CELLS = nd(40)
DL = nd(0.2)
DEVICE = os.environ.get("PLAMN_TEST_ALLOCATOR", "CPU") != "CPU"
PATCH = nd(10)
STEPS = 6


def config(clusters, cells=CELLS, steps=STEPS, ppc=20, cold=False, **kwargs):
    """cold: the protons at rest (no bulk or thermal velocity): few particles, little noise, so a
    difference stands out"""
    ph.global_vars.sim = None
    ph.clearDict()
    sim = ph.Simulation(
        model_layout=os.environ.get("PLAMN_TEST_LAYOUT", "AoSMapped"),
        allocator=os.environ.get("PLAMN_TEST_ALLOCATOR", "CPU"),
        time_step_nbr=steps,
        time_step=0.005,
        cells=cells,
        dl=DL,
        largest_patch_size=PATCH,
        smallest_patch_size=PATCH,
        hyper_resistivity=0.001,
        resistivity=0.001,
        clusters=clusters,
        **kwargs,
    )
    L = [c * d for c, d in zip(cells, DL)]

    def wave(*xs):
        # a periodic bump at the centre, for the tagging
        bump = np.prod([1 - np.cos(2 * np.pi * x / n) for x, n in zip(xs, L)], axis=0)
        return 1.0 + 0.5 * (bump / 2**NDIM) ** 4

    def const(v):
        return lambda *xs: v + 0.0 * xs[0]

    def speed(f):
        return const(0.0) if cold else f

    ph.MaxwellianFluidModel(
        bx=const(1.0),
        by=lambda *xs: 0.6 * (wave(*xs) - 1.0),
        bz=const(0.0),
        protons={
            "charge": 1,
            "density": wave,
            "vbulkx": speed(lambda *xs: 0.2 * wave(*xs)),
            "vbulky": speed(const(0.1)),
            "vbulkz": const(0.0),
            "vthx": speed(const(0.5)),
            "vthy": speed(const(0.5)),
            "vthz": speed(const(0.5)),
            "nbr_part_per_cell": ppc,
            "init": {"seed": 1234},
        },
    )
    ph.ElectronModel(closure="isothermal", Te=0.0)
    return sim


def run(clusters, steps=STEPS, **kwargs):
    simulator = (
        ph.Simulator(config(clusters, steps=steps, **kwargs), log_to_file=False)
        .setup()
        .initialize()
    )
    try:
        for _ in range(steps):
            simulator.advance()
        return state(simulator)
    finally:
        simulator.reset()


FIXED = {"L0": {"B0": [nd(10), nd(25)]}}
TAGGING = dict(refinement="tagging", max_nbr_levels=2, tagging_threshold=0.01)

CLUSTERS = {
    "all": lambda: ph.clusters(mode="all"),
    "blocks1": lambda: ph.clusters(mode="blocks", cells=PATCH[0]),
    "blocks2": lambda: ph.clusters(mode="blocks", cells=2 * PATCH[0]),
    "coupling": lambda: ph.clusters(mode="coupling"),
    # two clusters on this small level (the default margin covers it), one sets object
    "coupling0": lambda: ph.clusters(mode="coupling", margin=0),
}


def assert_close(test, a, b, name):
    """states a and b of runs over other storage (sets per cluster or not): the loops over the
    sets differ, so their rounding may (a CPU's, a compiler's), by far less than the values"""
    test.assertEqual(sorted(a), sorted(b), name)
    for k in a:
        scale = max(1.0, float(np.max(np.abs(a[k]), initial=0)))
        diff = float(np.max(np.abs(a[k] - b[k]), initial=0))
        if diff:
            print(f"{name} {k}: max diff {diff:.3e}", flush=True)
        test.assertLessEqual(diff, 1e-13 * scale, f"{name} {k}")


def lagged(**kwargs):
    """an 80 cells a side level 0, its level 1 central: room for the margin around it"""
    return dict(
        cells=nd(80),
        refinement_boxes={"L0": {"B0": [nd(35), nd(44)]}},
        work_mode=ph.work_mode(clusters=True),
        **kwargs,
    )


class ClusterSetsTest(unittest.TestCase):
    def assertSame(self, a, b, name):
        assert_close(self, a, b, name)

    def check(self, steps=False, **kwargs):
        """steps: each level's step per cluster too"""
        ph.startMPI()
        one = run(None, **kwargs)
        if steps:
            kwargs["work_mode"] = ph.work_mode(clusters=True)
        for name, clusters in CLUSTERS.items():
            self.assertSame(one, run(clusters(), **kwargs), name)

    def test_fixed_boxes(self):
        self.check(refinement_boxes=FIXED)

    def test_tagging_regrids(self):
        self.check(**TAGGING)

    def test_steps_per_cluster(self):
        self.check(steps=True, refinement_boxes=FIXED)

    def test_steps_per_cluster_tagging(self):
        self.check(steps=True, **TAGGING)

    def assertEqualState(self, a, b, prefix=""):
        """the same bits, on the device within assert_close's tolerance (its deposits' atomics add
        in any order: a run differs from itself)"""
        keys = sorted(k for k in a if k.startswith(prefix))
        self.assertEqual(keys, sorted(k for k in b if k.startswith(prefix)))
        if DEVICE:
            return assert_close(
                self, {k: a[k] for k in keys}, {k: b[k] for k in keys}, prefix
            )
        for k in keys:
            np.testing.assert_array_equal(a[k], b[k], k)

    def test_coupling_lag_four_is_in_step(self):
        """coupling lag 1 to 4: the rest's last stages after the finer level's steps, what the
        first's border read of the rest's before the rest made it made good (lag 2: ohm3 redone;
        lag 3: the rest's border sums added late; lag 4: its push too, its leavers gathered late
        and the first's border redeposited): every level as in step, bit equal to lag 2, lags 3
        and 4 adding the border sums in another order. Few particles: fast; warm, so some cross
        between the clusters. Tiled layouts: tiles of 2 by 2 a patch, so the late sums meet
        patches summed already"""
        ph.startMPI()
        kwargs = lagged(
            steps=3, ppc=5, tiling=ph.tiling(mode="count", counts=(2, 2, 1))
        )
        clusters = dict(mode="coupling", margin=6)
        ref = run(ph.clusters(**clusters), **kwargs)
        for lag in (1, 2):
            with self.subTest(lag=lag):
                self.assertEqualState(
                    ref, run(ph.clusters(lag=lag, **clusters), **kwargs)
                )
        for lag in (3, 4):
            self.assertSame(
                ref, run(ph.clusters(lag=lag, **clusters), **kwargs), f"lag {lag}"
            )

    def test_coupling_retune_is_in_step(self):
        """coupling lag 4 retuned every 2 coarse steps (a lockstep one, then a lagged one, timed,
        then the faster), the lagged stages on an executor: in step all the same"""
        ph.startMPI()
        kwargs = lagged(steps=4, ppc=5)
        clusters = dict(mode="coupling", margin=6)
        ref = run(ph.clusters(**clusters), **kwargs)
        kwargs["work_mode"] = ph.work_mode(clusters=True, groups=(2, 1), quantum=2)
        self.assertSame(
            ref, run(ph.clusters(lag=4, retune=2, **clusters), **kwargs), "retune"
        )

    def test_coupling_lag_keeps_the_finer_level(self):
        """coupling lag 9: the first cluster's whole step alone before the finer level's: what the
        finer level reads unchanged a coarse step on (the margin keeps the rest's lag from it),
        the rest not caught up; margin 0: the lag reaches it"""
        ph.startMPI()
        kwargs = lagged(steps=1)
        ref = run(ph.clusters(mode="coupling", margin=0), **kwargs)
        got = run(ph.clusters(mode="coupling", lag=9), **kwargs)
        self.assertEqualState(ref, got, "L1")
        if plamn.etc.mpi_size() == 1:
            near = run(ph.clusters(mode="coupling", margin=0, lag=9), **kwargs)
            self.assertTrue(
                any(
                    not np.array_equal(near[k], ref[k])
                    for k in ref
                    if k.startswith("L1")
                )
            )


if __name__ == "__main__":
    unittest.main()
