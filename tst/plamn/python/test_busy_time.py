"""the decomposition log's busy time against the particles (test_load_balancing's level): a
timing test, so run alone, outside the main loop (phlop: tst/plamn/python/.phlop.exec.yaml's
timing phase, --phases timing --tags timing), a neighbour's preemptions not in its times.
From the plamn root (tst/plamn/python on the path for test_load_balancing):

    export PYTHONPATH=.:$PHARE/pyphare:tst/plamn/python
    python3 -m tst.plamn.python.test_busy_time
    mpirun -n 3 python3 -m tst.plamn.python.test_busy_time
"""

import os
import unittest
from pathlib import Path
from statistics import median

from test_load_balancing import config, density_empty_middle
from timing import timing_slack

import plamn.backend.phare as ph
from plamn import plamn_etc


class BusyTimeTest(unittest.TestCase):
    def tearDown(self):
        if hasattr(self, "simulator"):
            self.simulator.reset()

    def test_busy_time_follows_particles(self):
        """the decomposition log's busy time (each patch's work in the advance) against its
        particles and cells: with one population absent from the middle, particles per patch do
        not follow cells, and a particle's cost is clear of a cell's; on more ranks the busy
        time's imbalance follows the particles'"""
        from plamn.amr import cost_fit, read_decomposition

        ph.startMPI()
        size = plamn_etc.mpi_size()
        # wall times are noisy: each run's measures, then their medians
        steps, repeats = 12, 3
        fits = []
        for repeat in range(repeats):
            path = Path("phare_outputs") / f"busy_n{size}_{repeat}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            os.environ.update(
                PLAMN_DECOMPOSITION=str(path), PLAMN_DECOMPOSITION_EVERY="1"
            )
            try:
                self.simulator = (
                    ph.Simulator(config(density_empty_middle, steps), log_to_file=False)
                    .setup()
                    .initialize()
                )
                for _ in range(steps):
                    self.simulator.advance()
            finally:
                for key in ("PLAMN_DECOMPOSITION", "PLAMN_DECOMPOSITION_EVERY"):
                    os.environ.pop(key)
                if hasattr(self, "simulator"):
                    self.simulator.reset()
                    del self.simulator
            plamn_etc.mpi_barrier()
            if plamn_etc.mpi_rank() != 0:
                continue
            records = read_decomposition(path)
            self.assertEqual(
                cost_fit(records)["n"], steps * 100
            )  # every patch, every step
            # each patch's fastest step: CI runs jobs side by side (ranks oversubscribed), and a
            #  ~1 ms patch's wall time takes every preemption (every row: r2 0.19 there)
            fit = cost_fit(records, reduce="min")
            self.assertEqual(fit["n"], 100)
            self.assertGreater(fit["a"], 0)  # a particle costs time
            fits.append(fit)
        if plamn_etc.mpi_rank() != 0:
            return
        slack = timing_slack()
        # medians: one run preempted on a shared runner (a gap of 0.34 beside two of 0.17) moves
        #  a mean, not a median
        r2 = median(fit["r2"] for fit in fits)
        print(
            f"busy time fit r2 {[round(f['r2'], 3) for f in fits]}, median {r2:.3f} >",
            0.5 / slack,
        )
        self.assertGreater(r2, 0.5 / slack)
        if size > 1:
            gaps = [
                abs(lvl["imbalance"] - lvl["weight_imbalance"])
                for fit in fits
                for line in fit["imbalance"]
                for lvl in line["levels"]
            ]
            gap = median(gaps)
            print(
                f"busy vs weight imbalance gaps {[round(g, 3) for g in gaps]}, median {gap:.3f} <",
                0.1 * slack,
            )
            self.assertLess(gap, 0.1 * slack)


if __name__ == "__main__":
    unittest.main()
