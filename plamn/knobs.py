"""plamn's Simulation knobs: Simulation(<knob>=...) takes the knob's spec, ph.<knob>(...), or a
dict of the same arguments, {"mode": ..., **params} (mode left out: the knob's default), made
into that spec and checked the same way:

    ph.Simulation(..., tiling=ph.tiling(mode="fit", max_tile_size=8))
    ph.Simulation(..., tiling={"mode": "fit", "max_tile_size": 8})  # the same spec

A spec writes itself into the dict when called with a dict populator, spec(dp). Nothing is
imported until a knob is used."""

import importlib
from dataclasses import fields

# knob -> (module, its builder, the spec's base class); ph.<knob> is the builder
KNOBS = {
    "tiling": ("plamn.tiling", "tiling", "Tiling"),
    "clusters": ("plamn.clusters", "clusters", "Clusters"),
    "partition": ("plamn.load_balancing", "partition", "Partition"),
    "decomposition": ("plamn.load_balancing", "decomposition", "Decomposition"),
    "decoupling": ("plamn.decoupling", "decoupling", "Decoupling"),
    "coupling": ("plamn.coupling", "coupling", "Coupling"),
    "work_mode": ("plamn.work_mode", "work_mode", "WorkMode"),
    "threading": ("plamn.threads", "threading", "Threading"),
    "regridding": ("plamn.regrid", "regridding", "Regrid"),
    "tuning": ("plamn.tuning", "tuning", "Tuning"),
}


def made(knob, cls, params):
    """cls(**params), a parameter cls has not refused by name"""
    names = [f.name for f in fields(cls)]
    unknown = sorted(set(params) - set(names))
    if unknown:
        mode = None if "mode" in names else getattr(cls, "mode", None)  # a mode's own class
        of = f" mode {mode}" if mode else ""
        raise ValueError(f"{knob}{of}: no {unknown}, its parameters: {names}")
    return cls(**params)


def spec(knob, value):
    """value as knob's spec: a spec as it is, a dict through the knob's builder"""
    module_name, builder, base = KNOBS[knob]
    module = importlib.import_module(module_name)
    if isinstance(value, getattr(module, base)):
        return value
    if isinstance(value, dict):
        return getattr(module, builder)(**value)
    raise ValueError(f"Simulation {knob}: ph.{knob}(...) or a dict of its arguments, not {value!r}")


def write(sim, dp):
    """each knob given to the simulation, written into the dict"""
    for knob in KNOBS:
        value = getattr(sim, knob, None)
        if value is not None:
            spec(knob, value)(dp)
