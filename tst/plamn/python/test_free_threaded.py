"""a free-threaded Python with its GIL off (doc/simulator/initialization.md): plamn's modules keep
it off when imported (built free threaded: mkn.py's -DNB_FREE_THREADED), and the initialization
calls the python profiles from the pools, more than one thread, as it calls C++ ones. Skipped on
a Python with a GIL, or one started with it on (PYTHON_GIL=1): the GIL's state taken before plamn
is imported, so a module turning it back on fails the test, not skips it
"""

import sys
import sysconfig

free_threaded = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
gil_off = free_threaded and not sys._is_gil_enabled()  # before plamn's imports

import threading  # noqa: E402
import unittest  # noqa: E402

import plamn.backend.phare as ph  # noqa: E402
from tst.plamn.python import test_threaded_init  # noqa: E402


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
            # plamn's modules imported: the GIL still off
            self.assertFalse(sys._is_gil_enabled())
            self.assertGreater(len(callers), 1)  # on the pools, not the calling thread alone
        finally:
            simulator.reset()


if __name__ == "__main__":
    unittest.main()
