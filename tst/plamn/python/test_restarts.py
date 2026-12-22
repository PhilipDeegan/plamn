"""restarts, in memory: a simulation
writes a restart at step 4 and keeps running; a second one, restart_time at step 4, loads it.
Both live in the same process (plamn has no process wide state), so they are compared directly,
without diagnostics: at the restart time and after every step after it, the same levels and
patches, B, E and the moments on every level, and every patch's particles, bit for bit.

The restart is written in memory order (no sort): the restarted run continues identically on
the same ranks. Run with any number of ranks (the same for both), e.g.

    mpirun -n 3 python3 -m unittest tst.plamn.python.test_restarts   (phlop: --tags mpi)
"""

import shutil
import subprocess
import sys
import unittest
from datetime import timedelta
from pathlib import Path
from time import sleep

import numpy as np

import plamn
import plamn.backend.phare as ph

timestep = 0.001
restart_step = 4


def setup_model(ppc=100, polytropic=False):
    """protons and alpha, a tanh by; polytropic: the electrons'
    (#91), Pe varying so that their entropy s = Pe / n^gamma does"""
    sim = ph.global_vars.sim
    L = sim.simulation_domain()[0]

    def S(x, x0, width):
        return 0.5 * (1 + np.tanh((x - x0) / width))

    def by(x):
        v1, v2 = -1, 1.0
        return v1 + (v2 - v1) * (S(x, L * 0.25, 1) - S(x, L * 0.75, 1))

    def b2(x):
        return by(x) ** 2 + 0.5**2

    def T(x):
        return 1 - b2(x) * 0.5

    def const(v):
        return lambda x: v + 0 * x

    def vvv(vx):
        return {
            "vbulkx": const(vx),
            "vbulky": const(0.0),
            "vbulkz": const(0.0),
            "vthx": T,
            "vthy": T,
            "vthz": T,
        }

    ph.MaxwellianFluidModel(
        bx=const(0.0),
        by=by,
        bz=const(0.5),
        protons={
            "mass": 1,
            "charge": 1,
            "density": const(1.0),
            **vvv(2.0),
            "nbr_part_per_cell": ppc,
            "init": {"seed": 1337},
        },
        alpha={
            "mass": 4.0,
            "charge": 1,
            "density": const(1.0),
            **vvv(3.0),
            "nbr_part_per_cell": ppc,
            "init": {"seed": 2334},
        },
    )
    if polytropic:
        ph.ElectronModel(
            closure="polytropic",
            Pe=lambda x: 0.24 * (1 + 0.1 * np.sin(2 * np.pi * x / L)),
        )
    else:
        ph.ElectronModel(closure="isothermal", Te=0.12)


def simulation(
    restart_dir,
    restart_time=None,
    restart_options=None,
    setup=True,
    polytropic=False,
    levels=(),
    **kwargs,
):
    """a Simulator, set up and initialized; restart_options: as is, else a restart at
    restart_step (restart_time None) or restarting at restart_time; setup=False: the Simulation;
    levels: plamn.hier levels added to it (Simulation.add_level)
    """
    ph.global_vars.sim = None
    ph.clearDict()
    if restart_options is None:
        restart_options = dict(dir=restart_dir, mode="overwrite")
        if restart_time is None:
            restart_options["timestamps"] = [timestep * restart_step]
        else:
            restart_options["restart_time"] = restart_time
    args = dict(
        time_step_nbr=10,
        time_step=timestep,
        cells=200,
        dl=0.3,
        hyper_resistivity=0.001,
        restart_options=restart_options,
    )
    args.update(kwargs)
    sim = ph.Simulation(**args)
    setup_model(polytropic=polytropic)
    for level in levels:
        sim.add_level(level)
    if not setup:
        return sim
    return ph.Simulator(sim, log_to_file=False).setup().initialize()


def sorted_particles(comps):
    """a patch's particles in one order whatever their arrays' (arrivals are appended in the
    order they are selected, which a restart's rebuilt cell maps change): by every column"""
    columns = [c.reshape(len(c), -1) for c in comps.values()]
    if not columns or not len(columns[0]):
        return comps
    keys = np.concatenate(columns, axis=1)
    order = np.lexsort(keys.T[::-1])
    return {name: c[order] for name, c in comps.items()}


def state(simulator, restarted=False):
    """everything the restarted run must match: per level B, E, moments, particles; the
    polytropic electrons' Pe, and their entropy Se after a step (a stage's: restarted, the
    run's first stage sets it)"""
    cpp = simulator.cpp_sim
    pops = ["protons", "alpha"]
    out = {"summary": cpp.summary(), "time": cpp.currentTime()}
    dw = simulator.data_wrangler()
    polytropic = ph.global_vars.sim.electrons.closure.name() == "polytropic"
    for ln in range(cpp.n_levels()):
        for q in (["Pe"] + ([] if restarted else ["Se"])) if polytropic else []:
            out[f"{q}@{ln}"] = np.asarray(cpp.level_values(q, ln))
        for q in ["EM_B", "EM_E"]:
            for c in "xyz":
                out[f"{q}_{c}@{ln}"] = np.asarray(cpp.level_values(f"{q}_{c}", ln))
        for pop in pops:
            for q in ["density", "charge_density"]:
                out[f"{pop}_{q}@{ln}"] = np.asarray(cpp.level_values(f"{pop}_{q}", ln))
            for c in "xyz":
                out[f"{pop}_flux_{c}@{ln}"] = np.asarray(
                    cpp.level_values(f"{pop}_flux_{c}", ln)
                )
            # this rank's particles of the level, whatever holds them (patches, their tiles:
            #  a restart may change the tile size)
            comps = {}
            for pd in dw.getPatchLevel(ln).getParticles(pop):
                for name, view in pd.data.components().items():
                    comps.setdefault(name, []).append(np.array(view))
            comps = {name: np.concatenate(parts) for name, parts in comps.items()}
            if "weight" in comps:  # not the chunked layouts' gaps
                kept = comps["weight"] != 0
                comps = {name: c[kept] for name, c in comps.items()}
            for name, values in sorted_particles(comps).items():
                out[f"{pop}@{ln}:{name}"] = values
    return out


class RestartsTest(unittest.TestCase):
    def setUp(self):
        ph.startMPI()
        # the same on every rank of a run, its own per test and rank count: phlop runs a test
        #  on 1 and on 3 ranks at the same time
        name = f"{self.id().split('.')[-1]}_np{plamn.etc.mpi_size()}"
        self.dir = str(Path("phare_outputs/plamn_test_restarts") / name)
        self.simulators = []

    def tearDown(self):
        for s in self.simulators:
            s.reset()
        plamn.etc.mpi_barrier()
        if self.rank0():
            shutil.rmtree(self.dir, ignore_errors=True)

    def rank0(self):
        return plamn.etc.mpi_rank() == 0

    def assertSameState(self, a, b, when):
        self.assertEqual(sorted(a), sorted(b), when)
        for key in a:
            if isinstance(a[key], np.ndarray) and a[key].dtype.kind == "f":
                # the same to rounding: sums in another order (particles arrive in another)
                np.testing.assert_allclose(
                    a[key], b[key], rtol=1e-12, atol=1e-14, err_msg=f"{key} {when}"
                )
            elif isinstance(a[key], np.ndarray):
                np.testing.assert_array_equal(a[key], b[key], err_msg=f"{key} {when}")
            else:
                self.assertEqual(a[key], b[key], f"{key} {when}")

    def run_both(self, steps, restarted=None, **kwargs):
        """restarted: the restarted run's simulation keywords over kwargs (its tiling)"""
        first = simulation(self.dir, **kwargs)
        self.simulators.append(first)
        for _ in range(restart_step):
            first.advance()  # the restart is written after step 4
        restart_time = timestep * restart_step
        written = Path(plamn.etc.restart_path_for_time(self.dir, restart_time))
        self.assertTrue((written / "restart.h5").exists(), written)

        second = simulation(
            self.dir, restart_time=restart_time, **{**kwargs, **(restarted or {})}
        )
        self.simulators.append(second)
        self.restarted = second
        self.assertEqual(second.cpp_sim.currentTime(), first.cpp_sim.currentTime())
        self.assertSameState(
            state(first, restarted=True), state(second, restarted=True), "at the restart"
        )
        for step in range(restart_step, steps):
            first.advance()
            second.advance()
            self.assertSameState(state(first), state(second), f"after step {step + 1}")
        return first

    def test_one_level(self):
        self.run_both(steps=8, refinement_boxes={})

    def test_declared_levels(self):
        """levels added to the simulation: the restart loads them from its file (not their
        declarations, a maxwell level 1 here)"""
        from plamn import hier

        levels = [hier.HybridLevel(), hier.HybridLevel([([10], [19])], initialize="maxwell")]
        first = self.run_both(steps=5, levels=levels)
        self.assertEqual(first.cpp_sim.n_levels(), 2)

    def test_refinement_boxes(self):
        first = self.run_both(steps=5, refinement_boxes={"L0": {"B0": [[10], [19]]}})
        self.assertEqual(first.cpp_sim.n_levels(), 2)

    def test_tagging(self):
        first = self.run_both(steps=10, refinement="tagging", max_nbr_levels=3)
        self.assertGreater(first.cpp_sim.n_levels(), 1)

    # the polytropic electrons (#91): their entropy stored, Pe rebuilt from it
    @unittest.skip("the polytropic closure is disabled for now (#91)")
    def test_polytropic_one_level(self):
        self.run_both(steps=8, refinement_boxes={}, polytropic=True)

    @unittest.skip("the polytropic closure is disabled for now (#91)")
    def test_polytropic_refinement_boxes(self):
        first = self.run_both(
            steps=5, refinement_boxes={"L0": {"B0": [[10], [19]]}}, polytropic=True
        )
        self.assertEqual(first.cpp_sim.n_levels(), 2)

    @unittest.skip("the polytropic closure is disabled for now (#91)")
    def test_polytropic_tagging(self):
        first = self.run_both(
            steps=10, refinement="tagging", max_nbr_levels=3, polytropic=True
        )
        self.assertGreater(first.cpp_sim.n_levels(), 1)

    # the chunked layouts: their domains' gaps not written, laid out again after writing as when
    #  loading (./mkn.py --layout SoAChunked AoS4SoAChunked, else skipped); encoded: the ions'
    #  delta fixed4 and v float, columns without an HDF5 type written raw
    def chunked(self, layout="SoAChunked", encoded=False):
        import importlib.util

        from plamn import particle_precision as pp

        precision = pp.particle_precision(delta="fixed4", v="float") if encoded else None
        suffix = precision.suffix() if encoded else ""
        if importlib.util.find_spec(f"plamn.plamn_cpp_1_1_2_{layout}_CPU{suffix}") is None:
            flags = precision.flags() if encoded else ""
            self.skipTest(f"no 1D {layout}{suffix} module (./mkn.py --layout {layout}{flags})")
        return dict(model_layout=layout, **({"particle_precision": precision} if encoded else {}))

    def test_one_level_chunked(self):
        self.run_both(steps=8, refinement_boxes={}, **self.chunked())

    def test_tagging_chunked(self):
        first = self.run_both(
            steps=10, refinement="tagging", max_nbr_levels=3, **self.chunked()
        )
        self.assertGreater(first.cpp_sim.n_levels(), 1)

    def test_tagging_chunked_encoded(self):
        first = self.run_both(
            steps=10, refinement="tagging", max_nbr_levels=3, **self.chunked(encoded=True)
        )
        self.assertGreater(first.cpp_sim.n_levels(), 1)

    def test_chunked_restart_with_another_precision_refused(self):
        """encoded particles' checkpoint (delta fixed4, v float) restarted by the default
        module: refused, the written and the reading schemas named (damn's read_checkpoint)"""
        if plamn.etc.mpi_size() > 1:
            self.skipTest("serial: the restart runs in a process of its own")
        default = self.chunked()  # skipped without the default module
        first = simulation(self.dir, refinement_boxes={}, **self.chunked(encoded=True))
        self.simulators.append(first)
        for _ in range(restart_step):
            first.advance()
        restart_time = timestep * restart_step
        done = subprocess.run(  # another plamn module: its own process
            [sys.executable, __file__, "--restart", self.dir, repr(restart_time),
             default["model_layout"]],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("written as", done.stdout + done.stderr)

    def test_one_level_aos4soa_chunked(self):
        self.run_both(steps=8, refinement_boxes={}, **self.chunked("AoS4SoAChunked"))

    def test_tagging_aos4soa_chunked(self):
        chunked = self.chunked("AoS4SoAChunked")
        first = self.run_both(steps=10, refinement="tagging", max_nbr_levels=3, **chunked)
        self.assertGreater(first.cpp_sim.n_levels(), 1)

    # tiled particles: a patch's tiles stored as one array, the tiles not (their size may change)
    def test_one_level_wints(self):
        self.run_both(steps=8, refinement_boxes={}, **self.chunked("SoAChunkedWinTS"))

    def test_tagging_wints(self):
        first = self.run_both(
            steps=10, refinement="tagging", max_nbr_levels=3, **self.chunked("SoAChunkedWinTS")
        )
        self.assertGreater(first.cpp_sim.n_levels(), 1)

    def test_tagging_wints_encoded(self):
        first = self.run_both(
            steps=10,
            refinement="tagging",
            max_nbr_levels=3,
            **self.chunked("SoAChunkedWinTS", encoded=True),
        )
        self.assertGreater(first.cpp_sim.n_levels(), 1)

    def test_wints_restarted_with_other_tiles(self):
        """tiles of at most 10 cells (the default) written, of at most 6 loaded"""
        first = self.run_both(
            steps=8,
            refinement_boxes={},
            restarted={"tiling": ph.tiling(max_tile_size=6)},
            **self.chunked("SoAChunkedWinTS"),
        )

        def tiles(simulator):  # the wrangler's particle patch datas: a tile each
            return len(simulator.data_wrangler().getPatchLevel(0).getParticles("protons"))

        self.assertGreater(tiles(self.restarted), tiles(first))

    def test_restarts_elapsed_time(self):
        """a restart after 1 s of wall time: the first advance after a 2 s wait writes it"""
        opts = dict(
            dir=self.dir, mode="overwrite", elapsed_timestamps=[timedelta(seconds=1)]
        )
        sim = simulation(
            self.dir, restart_options=opts, setup=False, refinement_boxes={}
        )
        self.assertEqual(sim.restart_options["elapsed_timestamps"], [1])
        first = (
            ph.Simulator(sim, log_to_file=False).setup().cpp_initialize()
        )  # no dump at t0
        self.simulators.append(first)
        sleep(2)
        first.advance()  # writes the restart, at the first step
        first.advance()

        second = simulation(self.dir, restart_time=timestep, refinement_boxes={})
        self.simulators.append(second)
        second.advance()
        self.assertSameState(state(first), state(second), "after step 2")

    def test_mode_conserve(self):
        """mode="conserve" leaves out the timestamps there is already a restart for"""
        self.simulators.append(simulation(self.dir, refinement_boxes={}))
        for _ in range(restart_step):
            self.simulators[-1].advance()
        opts = dict(dir=self.dir, mode="conserve", timestamps=[timestep * restart_step])
        sim = simulation(
            self.dir, restart_options=opts, setup=False, refinement_boxes={}
        )
        self.assertEqual(len(sim.restart_options["timestamps"]), 0)

    def test_trailing_slash(self):
        """dir//: still one directory per time"""
        opts = dict(dir=self.dir + "//", mode="overwrite", timestamps=[timestep])
        s = simulation(self.dir, restart_options=opts, refinement_boxes={})
        self.simulators.append(s)
        s.advance()
        written = plamn.etc.restart_path_for_time(self.dir + "//", timestep)
        self.assertTrue((Path(written) / "restart.h5").exists(), written)

    def test_advanced_restarts_options(self):
        """keep_last 3 and restart_time "auto": a restart every step for 7 steps, then from the
        last for 3 more: only the 8th to 10th steps' are left, the next "auto" is the 10th
        """
        from pyphare.pharein import restarts

        def run(steps, timestamps):
            opts = dict(
                dir=self.dir,
                mode="overwrite",
                keep_last=3,
                timestamps=timestamps,
                restart_time="auto",
            )
            s = simulation(
                self.dir,
                restart_options=opts,
                time_step_nbr=steps,
                cells=10,
                refinement_boxes={},
            )
            self.simulators.append(s)
            for _ in range(steps):
                s.advance()
            return opts

        run(7, timestep * np.arange(8))
        opts = run(3, timestep * np.arange(7, 11))
        self.assertEqual(restarts.restart_time(dict(opts, restart_time="auto")), 0.01)
        if plamn.etc.mpi_rank() == 0:
            times = sorted(
                float(d.name) for d in Path(self.dir).iterdir() if d.is_dir()
            )
            np.testing.assert_allclose(times, timestep * np.arange(8, 11))

    def test_directory_names(self):
        """10 digits each side of the point: steps far below pyphare's 5 decimals apart"""
        etc = plamn.etc
        self.assertEqual(
            Path(etc.restart_path_for_time("d", 0.004)).name, "0000000000.0040000000"
        )
        self.assertNotEqual(
            etc.restart_path_for_time("d", 1e-6), etc.restart_path_for_time("d", 2e-6)
        )
        from pyphare.pharein import restarts

        self.assertEqual(restarts.format_time(0.004), "0000000000.0040000000")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--restart":  # a restart in a process of its own
        ph.startMPI()
        directory, time, layout = sys.argv[2], float(sys.argv[3]), sys.argv[4]
        simulation(directory, restart_time=time, refinement_boxes={}, model_layout=layout)
    else:
        unittest.main()
