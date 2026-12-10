"""2D, 3 ranks: every particle layout against the reference, AoSMapped CPU, through level 0
rebalances: test_hybrid_refinement's drifting beam (tagging, 2 levels), rebalanced at the start
of step 30 (patches moved between ranks, level 0 regridded onto its new boxes), compared after
step 40. Fields (B, E, the moments) on every level, each node once (patches of the layouts may
differ), the levels and the particles per level.

Each layout runs in its own processes (mpirun -n 3 python3 this_file --run layout out), rank 0
writing what they hold to an npz; a layout whose module is not built is skipped.

    python3 -m unittest tst.plamn.python.test_layouts_rebalance
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tst.plamn.python.test_layouts import LAYOUTS, REF, module_built

NDIM = 2
RANKS = 3
STEPS = 40
LB = dict(every=30, tol=0.05)
QUANTITIES = (
    [f"EM_{v}_{c}" for v in "BE" for c in "xyz"]
    + ["ions_charge_density", "protons_density", "beam_density"]
    + [f"{p}_flux_{c}" for p in ("protons", "beam") for c in "xyz"]
)
# 40 steps of two populations, the deposits' sums in another order (tiles, chunks): rounding
ATOL = 1e-12


def state(simulator):
    """per level, each quantity's nodes once (rows: index..., value, sorted by index), the
    particles; and the levels"""
    import numpy as np

    cpp = simulator.cpp_sim
    out = {"levels": np.array([cpp.n_levels()])}
    for ln in range(cpp.n_levels()):
        for q in QUANTITIES:
            points, values, _ = cpp.level_field(q, ln)
            rows = np.column_stack(
                [np.asarray(points, dtype=float).reshape(-1, NDIM), np.asarray(values)]
            )
            _, first = np.unique(rows[:, :NDIM], axis=0, return_index=True)  # sorted by index
            out[f"{q}@{ln}"] = rows[first]
        out[f"particles@{ln}"] = np.array([cpp.total_particle_count(ln)])
    return out


def run(layout, out):
    import numpy as np

    os.environ["PLAMN_TEST_LAYOUT"] = layout
    import plamn.etc
    from tst.plamn.python import test_hybrid_refinement as hr

    lb = hr.drift(LB, steps=STEPS, after=state)
    if plamn.etc.mpi_rank() == 0:
        np.savez(out, imbalance=np.asarray(lb["imbalance"]), **lb["after"])


class LayoutsRebalanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp(prefix="plamn_test_layouts_rebalance_"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def run_layout(self, layout):
        import numpy as np

        out = self.dir / f"{layout}.npz"
        done = subprocess.run(
            ["mpirun", "--oversubscribe", "-n", str(RANKS), sys.executable, __file__, "--run",
             layout, str(out)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(done.returncode, 0, f"{layout}\n{done.stdout}\n{done.stderr}")
        return dict(np.load(out))

    def test_rebalanced_layouts_match_the_reference(self):
        if not module_built(NDIM, *REF):
            self.skipTest(f"no {REF} module (./mkn.py --dim {NDIM} --layout {REF[0]})")
        layouts = [layout for layout, alloc in LAYOUTS
                   if alloc == "CPU" and module_built(NDIM, layout, alloc)]
        if not layouts:
            self.skipTest(f"no module to compare (./mkn.py --dim {NDIM} --layout SoAChunked)")
        import numpy as np

        ref = self.run_layout(REF[0])
        # the rebalance ran (at the start of step 30): the ranks' particles brought together
        every = LB["every"]
        self.assertLess(ref["imbalance"][every + 1], ref["imbalance"][every])
        for layout in layouts:
            with self.subTest(layout=layout):
                cmp = self.run_layout(layout)
                self.assertEqual(sorted(ref), sorted(cmp))
                failures, worst = [], 0.0
                for key in sorted(ref):
                    a, b = ref[key], cmp[key]
                    if key in ("levels", "imbalance") or key.startswith("particles@"):
                        if not np.array_equal(a, b):
                            failures.append(f"{key}: {a} vs {b}")
                        continue
                    if a.shape != b.shape or not np.array_equal(a[:, :NDIM], b[:, :NDIM]):
                        failures.append(f"{key}: other nodes {a.shape} vs {b.shape}")
                        continue
                    diff = np.max(np.abs(a[:, NDIM] - b[:, NDIM])) if a.size else 0.0
                    worst = max(worst, diff)
                    if not np.isfinite(diff) or diff > ATOL:  # a NaN compares false
                        failures.append(f"{key}: max |diff| {diff:.3e} > {ATOL:.0e}")
                print(f"rebalanced {layout}: max |diff| {worst:.1e}", file=sys.stderr)
                self.assertFalse(failures, f"{layout}:\n" + "\n".join(failures))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--run":
        run(*sys.argv[2:4])
    else:
        unittest.main()
