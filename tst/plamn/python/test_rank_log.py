"""where the simulator's std::cout goes: the input's simulation/log (input/log.hpp), which plamn
writes from pyphare's Simulator(log_to_file=...), no environment variable. log_to_file (pyphare's
default): .log/<rank>.out; False: the terminal, no file. A log a rank cannot open: every rank's
error, the others not left in collectives; ranks given different logs: every rank's error

    python3 -m tst.plamn.python.test_rank_log
"""

import os
import shutil
import unittest
from pathlib import Path

import alfven1d
from pyphare import cpp

import plamn.backend.phare as ph

DIR = Path("plamn_test_rank_log")  # the runs' working directories, a test's each: .log in it


def config():
    ph.global_vars.sim = None
    ph.clearDict()
    return alfven1d.config(cells=20, time_step_nbr=1, final_time=0.01, patch=10)


class RankLogTest(unittest.TestCase):
    def run_in_dir(self, blocked=None, **kwargs):
        """a simulator set up in the test's own directory under DIR (the tests may run at once,
        as processes of their own), emptied first: whether its rank's log file is there.
        blocked: a rank whose log path is made a directory first (it cannot be opened)"""
        cwd = Path.cwd()
        here = DIR / self._testMethodName
        ph.startMPI()
        simulator = ph.Simulator(config(), **kwargs)
        if cpp.mpi_rank() == 0:
            shutil.rmtree(here, ignore_errors=True)
            here.mkdir(parents=True)
            if blocked is not None:
                (here / ".log" / f"{blocked}.out").mkdir(parents=True)
        cpp.mpi_barrier()
        os.chdir(here)
        try:
            simulator.setup()
            rank = simulator.cpp_sim.rank()
            simulator.reset()
            exists = Path(f".log/{rank}.out").exists()
            cpp.mpi_barrier()  # every rank checked before a rerun empties it
            return exists
        finally:
            os.chdir(cwd)

    def test_log_to_file_a_file_per_rank(self):
        self.assertTrue(self.run_in_dir())
        self.assertNotIn("PHARE_LOG", os.environ)

    def test_no_log_to_file_no_file(self):
        self.assertFalse(self.run_in_dir(log_to_file=False))
        self.assertNotIn("PHARE_LOG", os.environ)

    def test_a_log_one_rank_cannot_open_fails_every_rank(self):
        ph.startMPI()
        with self.assertRaises(ValueError) as caught:  # pyphare's, from plamn's
            self.run_in_dir(blocked=cpp.mpi_size() - 1)
        cpp.mpi_barrier()  # every rank raised: none waits in a collective
        last = cpp.mpi_rank() == cpp.mpi_size() - 1
        expect = "the rank log" if last else "another rank's log"
        self.assertIn(expect, str(caught.exception.__cause__))

    def test_ranks_logging_differently_fail_every_rank(self):
        ph.startMPI()
        if cpp.mpi_size() < 2:
            self.skipTest("ranks")
        # rank 0's log cli, the others' null: set in the dict (pyphare's log_to_file differing
        #  would stop in pyphare's own barrier, before plamn)
        from pyphare.pharein.initialize import general

        populate = general.populate_amr

        def null_log(dp, sim):
            populate(dp, sim)
            dp.add_string("simulation/log", "null")

        if cpp.mpi_rank() != 0:
            general.populate_amr = null_log
        try:
            with self.assertRaises(ValueError) as caught:  # pyphare's, from plamn's
                self.run_in_dir(log_to_file=False)
        finally:
            general.populate_amr = populate
        cpp.mpi_barrier()  # every rank raised: none waits in a collective
        self.assertIn("the ranks' simulation/log differ", str(caught.exception.__cause__))


if __name__ == "__main__":
    unittest.main()
