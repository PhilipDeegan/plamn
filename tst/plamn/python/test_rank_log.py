"""where the simulator's std::cout goes: the input's simulation/log (input/log.hpp), which plamn
writes from pyphare's Simulator(log_to_file=...), no environment variable. log_to_file (pyphare's
default): .log/<rank>.out; False: the terminal, no file

    python3 -m tst.plamn.python.test_rank_log
"""

import os
import shutil
import unittest
from pathlib import Path

import alfven1d
from pyphare import cpp

import plamn.backend.phare as ph

DIR = Path("plamn_test_rank_log")  # the runs' working directory: .log in it


def config():
    ph.global_vars.sim = None
    ph.clearDict()
    return alfven1d.config(cells=20, time_step_nbr=1, final_time=0.01, patch=10)


class RankLogTest(unittest.TestCase):
    def run_in_dir(self, **kwargs):
        """a simulator set up in DIR, emptied first: whether its rank's log file is there"""
        cwd = Path.cwd()
        ph.startMPI()
        simulator = ph.Simulator(config(), **kwargs)
        if cpp.mpi_rank() == 0:
            shutil.rmtree(DIR, ignore_errors=True)
            DIR.mkdir()
        cpp.mpi_barrier()
        os.chdir(DIR)
        try:
            simulator.setup()
            rank = simulator.cpp_sim.rank()
            simulator.reset()
            exists = Path(f".log/{rank}.out").exists()
            cpp.mpi_barrier()  # every rank checked before the next test empties DIR
            return exists
        finally:
            os.chdir(cwd)

    def test_log_to_file_a_file_per_rank(self):
        self.assertTrue(self.run_in_dir())
        self.assertNotIn("PHARE_LOG", os.environ)

    def test_no_log_to_file_no_file(self):
        self.assertFalse(self.run_in_dir(log_to_file=False))
        self.assertNotIn("PHARE_LOG", os.environ)


if __name__ == "__main__":
    unittest.main()
