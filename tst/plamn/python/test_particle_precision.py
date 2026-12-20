"""the ions' particle precision (ph.particle_precision, plamn/particle_precision.py): the
builder's checks, the module it picks, and encoded chunked SoA runs against their double ones
(test_layouts' cases, each run its own process). The encoded modules:

    ./mkn.py --dim 1 --layout SoAChunked SoAChunkedWinTS --delta fixed4 --v float

a run whose module is not built is skipped.
"""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from plamn import particle_precision as pp
from tst.plamn.python import test_layouts

PRECISION = ("fixed4", "float")  # delta, v
# fixed4: deltas to 2^-32; float v: ~6e-8 relative; the fields follow from both
ATOL = dict(particles=1e-6, b=1e-7, e=1e-7, moments=1e-7)
CASES = {"SoAChunked": "advance_L2", "SoAChunkedWinTS": "advance_L1_tiles"}


def module(ndim, layout, precision):
    refined = test_layouts.REFINED[ndim]
    return f"plamn.plamn_cpp_{ndim}_1_{refined}_{layout}_CPU{precision.suffix()}"


class BuilderTest(unittest.TestCase):
    def test_defaults(self):
        p = pp.particle_precision()
        self.assertTrue(p.is_default())
        self.assertEqual(p.suffix(), "")
        self.assertEqual(p.species(), "")
        self.assertEqual(pp.of(None), p)
        p.check_layout("AoSMapped")  # the defaults build with any layout

    def test_named(self):
        p = pp.of({"delta": "fixed4", "v": "float"})
        self.assertEqual(p.suffix(), "_ions_d_fixed4_v_float_fp64")
        self.assertIn("Encoding::FixedPoint, 4", p.species())
        self.assertIn("Encoding::Float, 4", p.species())
        p.check_layout("SoAChunkedWinTS")
        with self.assertRaises(ValueError):
            p.check_layout("AoSMapped")

    def test_refused(self):
        for kwargs in (
            dict(delta="fixed7"),
            dict(delta="trunc1"),
            dict(v="fixed4"),  # fixed point: delta only
            dict(compute="fp16"),
            dict(delta="float", v="float", compute="fp32"),  # not built yet
        ):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                pp.particle_precision(**kwargs)

    def test_cpp_lib_names_the_module(self):
        import plamn

        class Sim:
            ndim, interp_order, refined_particle_nbr = 1, 1, 2
            model_layout, allocator = "SoAChunked", "CPU"
            particle_precision = pp.particle_precision(delta="trunc5", v="trunc6")

        name = "plamn.plamn_cpp_1_1_2_SoAChunked_CPU_ions_d_trunc5_v_trunc6_fp64"
        imported = []

        def not_built(module):  # whatever is built here
            imported.append(module)
            raise ModuleNotFoundError(f"No module named {module!r}", name=module)

        with (
            mock.patch("importlib.import_module", side_effect=not_built),
            self.assertRaises(ModuleNotFoundError) as e,
        ):
            plamn.cpp_lib(Sim)
        self.assertEqual(imported, [name])
        self.assertIn(name, str(e.exception))
        self.assertIn("--delta trunc5 --v trunc6 --compute fp64", str(e.exception))


class EncodedRunsTest(unittest.TestCase):
    NDIM = 1

    def run_case(self, case, layout, precision, out):
        done = subprocess.run(
            [sys.executable, test_layouts.__file__, "--run", case, str(self.NDIM), layout, "CPU",
             str(out), precision],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, **test_layouts.CASES[case].get("env", {})},
        )
        self.assertEqual(done.returncode, 0, f"{case} {layout}\n{done.stdout}\n{done.stderr}")
        return dict(np.load(out))

    def test_against_doubles(self):
        encoded = pp.particle_precision(*PRECISION)
        kind = {q: k for k, names in test_layouts.FIELDS.items() for q in names}
        for c in "xyz":
            kind[f"wrangler_B_{c}"] = kind[f"wrangler_dup_B_{c}"] = "b"
        ran = False
        with tempfile.TemporaryDirectory(prefix="plamn_test_particle_precision_") as tmp:
            for layout, case in CASES.items():
                built = [
                    importlib.util.find_spec(module(self.NDIM, layout, p)) is not None
                    for p in (pp.particle_precision(), encoded)
                ]
                if not all(built):
                    continue
                ran = True
                with self.subTest(layout=layout):
                    ref = self.run_case(case, layout, "", Path(tmp) / f"{layout}.npz")
                    cmp = self.run_case(case, layout, ",".join(PRECISION),
                                        Path(tmp) / f"{layout}_encoded.npz")
                    self.assertEqual(sorted(ref), sorted(cmp))
                    dups = {k: float(v[0]) for k, v in cmp.items() if "wrangler_dup_B_" in k
                            and v[0] != 0}
                    self.assertFalse(dups, f"{layout}: shared B nodes differ: {dups}")
                    failures = []
                    for key in sorted(ref):
                        a, b = ref[key], cmp[key]
                        if key.endswith(":levels") or "wrangler_dup_B_" in key:
                            self.assertTrue(np.array_equal(a, b), key)
                            continue
                        q = key.split(":", 1)[1].split("@")[0]
                        k = "particles" if q == "particles" else kind[q]
                        # not finite where the double run is (no value) and nowhere else
                        finite = np.isfinite(a)
                        if not np.array_equal(finite, np.isfinite(b)):
                            failures.append(f"{key}: not finite elsewhere than the double run")
                            continue
                        diff = np.max(np.abs(a[finite] - b[finite])) if finite.any() else 0.0
                        if diff > ATOL[k]:
                            failures.append(f"{key}: max |diff| {diff:.3e} > {ATOL[k]:.0e}")
                    self.assertFalse(failures, f"{layout}:\n" + "\n".join(failures))
        if not ran:
            self.skipTest("no encoded module: ./mkn.py --dim 1 --layout SoAChunked "
                          f"SoAChunkedWinTS --delta {PRECISION[0]} --v {PRECISION[1]}")


if __name__ == "__main__":
    unittest.main()
