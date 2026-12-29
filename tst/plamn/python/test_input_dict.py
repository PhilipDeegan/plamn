"""the dicts the C++ input reader is tested on (tst/plamn/input/test_from_dict.cpp): every key two
Python inputs add, as tst/plamn/input/<case>.dict.yaml: the dict's tree in YAML, each leaf's type
its tag (!int 100, !vector_int [3, 3], !function with no value), strings quoted; paths grouped under
their nodes in the order first added. The test fails when the Python input writes otherwise (or
the file is not YAML), the files then rewritten with

    PYTHONPATH=.:phare/pyphare python3 tst/plamn/python/test_input_dict.py
"""

import json
import math
import unittest
from pathlib import Path

import numpy as np
import yaml

import plamn
import plamn.backend.phare as ph

DATA = Path(__file__).resolve().parents[1] / "input"


def uniform():
    sim = ph.Simulation(
        time_step=0.005, time_step_nbr=10, cells=(100, 100), dl=(0.3, 0.3),
        hyper_resistivity=0.001, refinement_boxes={},
    )
    const = lambda v: lambda x, y: v + 0 * x
    ph.MaxwellianFluidModel(
        bx=const(1.0), by=const(0.0), bz=const(0.0),
        protons={
            "charge": 1, "mass": 1, "density": const(1.0), "nbr_part_per_cell": 100,
            "vbulkx": const(0.0), "vbulky": const(0.0), "vbulkz": const(0.0),
            "vthx": const(0.3), "vthy": const(0.3), "vthz": const(0.3), "init": {"seed": 1},
        },
    )
    ph.ElectronModel(closure="isothermal", Te=0.1)
    return sim


def harris():
    L = 0.5
    sim = ph.Simulation(
        time_step=0.005, final_time=0.05, cells=(200, 100), dl=(0.4, 0.4),
        hyper_resistivity=0.002, resistivity=0.001, max_nbr_levels=2,
        refinement="tagging", tagging_threshold=0.5,
    )
    _, Ly = sim.simulation_domain()

    def density(x, y):
        return 0.4 + 1.0 / np.cosh((y - Ly * 0.3) / L) ** 2 + 1.0 / np.cosh((y - Ly * 0.7) / L) ** 2

    def bx(x, y):
        return -1 + np.tanh((y - Ly * 0.3) / L) - np.tanh((y - Ly * 0.7) / L)

    zero = lambda x, y: 0 * x
    vth = lambda x, y: np.sqrt((0.7 - bx(x, y) ** 2 * 0.5) / density(x, y))
    ph.MaxwellianFluidModel(
        bx=bx, by=zero, bz=zero,
        protons={
            "charge": 1, "mass": 1, "density": density, "nbr_part_per_cell": 100,
            "vbulkx": zero, "vbulky": zero, "vbulkz": zero,
            "vthx": vth, "vthy": vth, "vthz": vth, "init": {"seed": 2},
        },
    )
    ph.ElectronModel(closure="isothermal", Te=0.0)
    return sim


CASES = {"uniform": uniform, "harris": harris}


def text(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(text(v) for v in value) + "]"
    if isinstance(value, str):
        return json.dumps(value)
    return "" if value is None else str(value)


class Recorder:
    """the Dict the input fills: each add logged as a line, then forwarded"""

    def __init__(self, inner):
        self.inner = inner
        self.tree = {}  # name: a node (dict) or a leaf ((type, value))

    def __getattr__(self, name):
        attr = getattr(self.inner, name)
        if not name.startswith(("add_", "addInitFunction", "addSpaceTimeFunction")):
            return attr

        def add(path, value, *args):
            if name.startswith("add_"):
                kind = name[4:]
            elif name.startswith("addSpaceTimeFunction"):
                kind = "space_time_function"
            else:
                kind = "function"
            shown = "" if kind.endswith("function") else value
            if hasattr(shown, "tolist"):
                shown = shown.tolist()
            if isinstance(shown, float) and not math.isfinite(shown):
                raise ValueError(f"{path}: {shown}")
            *nodes, leaf = path.strip("/").split("/")
            at = self.tree
            for node in nodes:
                at = at.setdefault(node, {})
            at[leaf] = (kind, text(shown))
            return attr(path, value, *args)

        return add


def entries(case):
    ph.global_vars.sim = None
    plamn.clear_dict()
    recorder = Recorder(plamn.current_dict())
    plamn._dict = recorder
    try:
        ph.populateDict(CASES[case]())
    finally:
        plamn._dict = recorder.inner
        plamn.clear_dict()
        ph.global_vars.sim = None
    return "".join(lines(recorder.tree))


def lines(tree, depth=0):
    for name, at in tree.items():
        if isinstance(at, dict):
            yield "  " * depth + name + ":\n"
            yield from lines(at, depth + 1)
        else:
            kind, value = at
            yield "  " * depth + f"{name}: !{kind}" + (f" {value}" if value else "") + "\n"


class InputDictTest(unittest.TestCase):
    def test_dicts_as_tested(self):
        for case in CASES:
            with self.subTest(case=case):
                written = (DATA / f"{case}.dict.yaml").read_text()
                self.assertEqual(entries(case), written)
                loader = type("Tagged", (yaml.SafeLoader,), {})
                loader.add_multi_constructor("!", lambda *_: None)
                self.assertIn("simulation", yaml.load(written, Loader=loader))


if __name__ == "__main__":
    for case in CASES:
        (DATA / f"{case}.dict.yaml").write_text(entries(case))
