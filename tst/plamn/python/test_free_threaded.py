"""a free-threaded Python with its GIL off (doc/simulator/initialization.md): plamn's modules keep
it off when imported (built free threaded: lang.nanobind's nanobind_free_threaded.h), and the
initialization calls the python profiles from the pools, more than one thread, as it calls C++
ones. Skipped on a Python with a GIL, or with it turned back on (PYTHON_GIL=1)
"""

import sys
import sysconfig
import threading
import unittest

import plamn.backend.phare as ph
from tst.plamn.python import test_threaded_init

free_threaded = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
gil_off = free_threaded and not sys._is_gil_enabled()


@unittest.skipUnless(gil_off, "a free-threaded Python with its GIL off")
class FreeThreadedTest(unittest.TestCase):
    def test_profiles_called_from_the_pools(self):
        ph.startMPI()
        sim = test_threaded_init.config(pools=4, threads=1)
        callers = set()
        density = ph.global_vars.sim.model.model_dict["protons"]["density"]

        def recorded(x, y):
            callers.add(threading.get_ident())
            return density(x, y)

        ph.global_vars.sim.model.model_dict["protons"]["density"] = recorded
        simulator = ph.Simulator(sim, log_to_file=False).setup().initialize()
        try:
            self.assertFalse(sys._is_gil_enabled())  # the modules imported, the GIL still off
            self.assertGreater(len(callers), 1)  # on the pools, not the calling thread alone
        finally:
            simulator.reset()


if __name__ == "__main__":
    unittest.main()
