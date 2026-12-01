"""the external magnetic field B0 (pyphare's DipoleExternalField, UserDefinedExternalField), on
plamn: B0 = curl A0 on every level at its making (initialization, regrid, restart), after every
step when it depends on time, untouched otherwise; dumped as EM_B0. Restarts recompute it from
the restarting run's input (declared, changed or dropped there), plamn's restart files never hold
it. Nothing reads B0 yet. 2D, any number of ranks, e.g.

    mpirun -n 3 python3 -m unittest tst.plamn.python.test_external_field   (phlop: --tags mpi)
"""

import glob
import os
import shutil
import unittest
from functools import partial
from pathlib import Path

import numpy as np

import plamn
import plamn.backend.phare as ph

cells = (40, 40)
dl = (0.2, 0.2)
time_step = 0.001
boxes = {"L0": {"B0": [(10, 10), (29, 29)]}}
patch_sizes = dict(smallest_patch_size=10, largest_patch_size=20)


def az(x, y):
    """bilinear: its curl (y, -x) is the discrete curl's, exactly"""
    return x * y


def az_twice(x, y):
    return 2.0 * x * y


def az_t(x, y, t):
    return x * y * (1.0 + t)


def dazdt(x, y, t):
    return x * y


def expected_b0(name, x, y, t=0.0):
    """B0 = curl A0 of the potentials above at the nodes"""
    return {"B0x": x * (1.0 + t), "B0y": -y * (1.0 + t), "B0z": np.zeros_like(x)}[name]


def any_fp_tol(a, b, atol, atol_fp32):
    """float32 dumps (built without PLAMN_DIAG_DOUBLES): atol_fp32"""
    fp32 = any(np.asarray(v).dtype == np.float32 for v in (a, b))
    return {"atol": atol_fp32 if fp32 else atol, "rtol": 0}


def plasma_model(sim):
    """two current sheets out of pressure balance: B moves the tagged region (regrids)"""

    def sheets(y):
        Ly = sim.simulation_domain()[1]
        return np.tanh((y - 0.3 * Ly) / 0.5) - np.tanh((y - 0.7 * Ly) / 0.5)

    def zero(x, y):
        return 0.0 * x

    ph.MaxwellianFluidModel(
        bx=lambda x, y: -1.0 + 2.0 * sheets(y),
        by=zero,
        bz=zero,
        protons={
            "charge": 1,
            "density": lambda x, y: 0.4 + 1.0 / np.cosh(sheets(y)) ** 2,
            **{f"vbulk{c}": zero for c in "xyz"},
            **{f"vth{c}": (lambda x, y: 0.3 + 0.0 * x) for c in "xyz"},
            "nbr_part_per_cell": 25,
        },
    )
    ph.ElectronModel(closure="isothermal", Te=0.0)


class ExternalFieldTest(unittest.TestCase):
    def setUp(self):
        ph.startMPI()
        self.dirs = []
        self.simulator = None

    def tearDown(self):
        if self.simulator is not None:
            self.simulator.reset()
        ph.global_vars.sim = None
        plamn.etc.mpi_barrier()
        if plamn.etc.mpi_rank() == 0:
            for d in self.dirs:
                shutil.rmtree(d, ignore_errors=True)

    def dir(self, suffix=""):
        # the same on every rank of a run, its own per test and rank count: phlop runs a test
        #  on 1 and on 3 ranks at the same time
        name = f"{self._testMethodName}{suffix}_np{plamn.etc.mpi_size()}"
        d = str(Path("phare_outputs/plamn_test_external_field") / name)
        self.dirs.append(d)
        return d

    def simulation(self, **kwargs):
        ph.global_vars.sim = None
        ph.clearDict()
        return ph.Simulation(**kwargs)

    def config(self, nbr_steps, external_field=None, **kwargs):
        """a short 2D run, EM_B0 dumped at every step and at the start"""
        timestamps = np.arange(nbr_steps + 1) * time_step
        sim = self.simulation(
            time_step=time_step,
            time_step_nbr=nbr_steps,
            cells=cells,
            dl=dl,
            diag_options={"format": "phareh5", "options": {"dir": self.dir(), "mode": "overwrite"}},
            **kwargs,
        )
        if external_field is not None:
            external_field()
        plasma_model(sim)
        if external_field is not None:
            ph.ElectromagDiagnostics(quantity="B0", write_timestamps=timestamps)
        return sim, timestamps

    def run_sim(self, sim):
        ph.Simulator(sim).run().reset()
        return ph.Run(sim.diag_options["options"]["dir"])

    def b0_levels(self, run, time):
        return run.GetB0(time, all_primal=False).levels(time)

    def assert_b0_is_exact(self, run, time, t_expected=0.0, min_levels=1):
        """every B0 node is curl A0 at its own coordinates"""
        levels = self.b0_levels(run, time)
        self.assertGreaterEqual(len(levels), min_levels, f"t={time}: {len(levels)} level(s)")
        nodes = 0
        for ilvl, level in levels.items():
            self.assertTrue(level.patches, f"t={time} level {ilvl} has no patch")
            for patch in level.patches:
                for name, pd in patch.patch_datas.items():
                    x, y = pd.meshgrid()
                    data = pd.dataset[:]
                    self.assertTrue(np.all(np.isfinite(data)), f"t={time} {ilvl} {name}")
                    expected = expected_b0(name, x, y, t_expected)
                    np.testing.assert_allclose(  # float32 dumps without PLAMN_DIAG_DOUBLES
                        data,
                        expected,
                        err_msg=f"t={time} lvl={ilvl} {name}",
                        **any_fp_tol(data, expected, atol=1e-12, atol_fp32=1e-6),
                    )
                    nodes += data.size
        self.assertGreater(nodes, 0, f"t={time}: nothing was checked")

    def test_b0_is_exact_on_every_level_at_init(self):
        sim, timestamps = self.config(
            nbr_steps=1,
            external_field=partial(ph.UserDefinedExternalField, a0z=az),
            refinement_boxes=boxes,
            **patch_sizes,
        )
        run = self.run_sim(sim)
        self.assert_b0_is_exact(run, timestamps[0], min_levels=2)
        self.assertTrue(run.GetB0(timestamps[0]).levels()[1].patches[0].attrs)

    def test_b0_is_exact_after_regrid(self):
        sim, timestamps = self.config(
            nbr_steps=10,
            external_field=partial(ph.UserDefinedExternalField, a0z=az),
            refinement="tagging",
            max_nbr_levels=2,
            nesting_buffer=1,
            clustering="tile",
            tag_buffer="1",
        )
        run = self.run_sim(sim)
        for time in timestamps:
            self.assert_b0_is_exact(run, time, min_levels=2)

    def test_time_dependent_b0_follows_the_dump_time(self):
        sim, timestamps = self.config(
            nbr_steps=5,
            external_field=partial(ph.UserDefinedExternalField, a0z=az_t, da0z_dt=dazdt),
            refinement_boxes=boxes,
            **patch_sizes,
        )
        run = self.run_sim(sim)
        for time in timestamps:
            self.assert_b0_is_exact(run, time, t_expected=time, min_levels=2)

    def test_static_b0_is_untouched_by_advance(self):
        sim, timestamps = self.config(
            nbr_steps=5,
            external_field=partial(
                ph.DipoleExternalField, position=(-5.0, -5.0), moment=(0.0, 1.0), radius=0.0
            ),
            refinement_boxes=boxes,
            **patch_sizes,
        )
        run = self.run_sim(sim)

        def b0_of(time):
            out = {}
            for ilvl, level in self.b0_levels(run, time).items():
                for patch in level.patches:
                    for name, pd in patch.patch_datas.items():
                        out[(ilvl, str(patch.box), name)] = pd.dataset[:].copy()
            return out

        first, last = b0_of(timestamps[0]), b0_of(timestamps[-1])
        self.assertTrue(first, "no B0 dumped")
        for key, values in first.items():
            self.assertTrue(np.all(np.isfinite(values)), str(key))
            self.assertIn(key, last)
            np.testing.assert_array_equal(values, last[key], err_msg=str(key))

    def test_dipole_radius_regularizes_the_center(self):
        """a dipole of radius R on a node: B0 finite everywhere, the uniformly magnetized
        cylinder's m / (2 pi R^2) within R"""
        center = tuple(0.5 * n * d for n, d in zip(cells, dl))
        moment, radius = (0.0, 1.0), 1.0
        sim, timestamps = self.config(
            nbr_steps=1,
            external_field=partial(
                ph.DipoleExternalField, position=center, moment=moment, radius=radius
            ),
            refinement_boxes=boxes,
            **patch_sizes,
        )
        run = self.run_sim(sim)
        uniform = {
            "B0x": moment[0] / (2.0 * np.pi * radius**2),
            "B0y": moment[1] / (2.0 * np.pi * radius**2),
            "B0z": 0.0,
        }
        levels = self.b0_levels(run, timestamps[0])
        self.assertGreaterEqual(len(levels), 2)
        inside = 0
        for ilvl, level in levels.items():
            for patch in level.patches:
                for name, pd in patch.patch_datas.items():
                    data = pd.dataset[:]
                    self.assertTrue(np.all(np.isfinite(data)), f"lvl={ilvl} {name}")
                    x, y = pd.meshgrid()
                    mask = np.hypot(x - center[0], y - center[1]) + pd.layout.dl[0] < radius
                    expected = np.full_like(data[mask], uniform[name])
                    np.testing.assert_allclose(
                        data[mask],
                        expected,
                        err_msg=f"{ilvl} {name}",
                        **any_fp_tol(data, expected, atol=1e-10, atol_fp32=1e-6),
                    )
                    inside += np.count_nonzero(mask)
        self.assertGreater(inside, 0, "no node inside the radius")

    def restart_pair(self, first_field, restarted_field):
        restart_time = 2 * time_step
        timestamps = [restart_time, 4 * time_step]
        first_dir, restarted_dir = self.dir(), self.dir("_restarted")

        def run(diag_dir, restart_options, external_field):
            sim = self.simulation(
                time_step=time_step,
                time_step_nbr=4,
                cells=cells,
                dl=dl,
                refinement_boxes=boxes,
                **patch_sizes,
                diag_options={
                    "format": "phareh5",
                    "options": {"dir": diag_dir, "mode": "overwrite"},
                },
                restart_options=restart_options,
            )
            if external_field is not None:
                external_field()
            plasma_model(sim)
            ph.ElectromagDiagnostics(quantity="B", write_timestamps=timestamps)
            if external_field is not None:
                ph.ElectromagDiagnostics(quantity="B0", write_timestamps=timestamps)
            ph.Simulator(sim).run().reset()

        run(first_dir, {"dir": first_dir, "mode": "overwrite", "timestamps": [restart_time]},
            first_field)
        run(restarted_dir, {"dir": first_dir, "mode": "overwrite", "restart_time": restart_time},
            restarted_field)
        return ph.Run(restarted_dir), timestamps, first_dir

    def test_restart_declaring_a_field_computes_b0(self):
        run, timestamps, _ = self.restart_pair(None, partial(ph.UserDefinedExternalField, a0z=az))
        for time in timestamps:
            self.assert_b0_is_exact(run, time, min_levels=2)

    def test_restart_with_other_parameters_takes_the_new_field(self):
        run, timestamps, _ = self.restart_pair(
            partial(ph.UserDefinedExternalField, a0z=az_twice),
            partial(ph.UserDefinedExternalField, a0z=az),
        )
        for time in timestamps:
            self.assert_b0_is_exact(run, time, min_levels=2)

    def test_restart_static_then_time_dependent_runs(self):
        run, timestamps, _ = self.restart_pair(
            partial(ph.UserDefinedExternalField, a0z=az),
            partial(ph.UserDefinedExternalField, a0z=az_t, da0z_dt=dazdt),
        )
        for time in timestamps:
            self.assert_b0_is_exact(run, time, t_expected=time, min_levels=2)

    def test_restart_dropping_the_field_runs(self):
        run, timestamps, first_dir = self.restart_pair(
            partial(ph.UserDefinedExternalField, a0z=az), None
        )
        self.assertFalse(os.path.exists(os.path.join(run.path, "EM_B0.h5")))
        for time in timestamps:
            self.assertGreaterEqual(len(run.GetB(time, all_primal=False).levels(time)), 2)

        # plamn's restart files: B0 recomputed on loading, never stored
        import h5py

        names = set()
        # restart_dir_for_time: a directory per time (the diagnostics are beside them)
        for path in glob.glob(os.path.join(first_dir, "*", "restart.h5")):
            with h5py.File(path, "r") as f:
                f.visit(lambda name: names.add(name.split("/")[-1]))
        self.assertTrue(names)
        self.assertFalse([n for n in names if "B0" in n or "dB0dt" in n])

    def test_b0_readback_without_field_raises(self):
        from pyphare.pharesee.hierarchy import hierarchy_from

        sim, _ = self.config(nbr_steps=2, refinement_boxes=boxes, **patch_sizes)
        self.simulator = ph.Simulator(sim)
        self.simulator.initialize()
        self.simulator.advance()
        self.simulator.advance()
        with self.assertRaises(RuntimeError):
            hierarchy_from(simulator=self.simulator, qty="EM_B0_x")


if __name__ == "__main__":
    unittest.main()
