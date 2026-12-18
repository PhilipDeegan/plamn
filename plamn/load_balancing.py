"""plamn's load balancing input beside pyphare's LoadBalancer (the rebalances): how a level's
patches get their ranks, Simulation(partition=ph.partition(...)) (doc/simulator/simulator.md),
and the decomposition log, Simulation(decomposition=ph.decomposition(...))
(doc/load_balancer/decomposition_log.md).

    ph.Simulation(..., partition=ph.partition("finest", spill=0.2))
    ph.Simulation(..., decomposition=ph.decomposition("decomposition.jsonl", every=1))

A spec called with a dict populator writes itself: spec(dp), under path."""

from dataclasses import dataclass

PARTITION_PATH = "simulation/AMR/loadbalancing"
DECOMPOSITION_PATH = "simulation/AMR/decomposition"


@dataclass
class Partition:
    mode = None

    def __call__(self, dp, path=PARTITION_PATH):
        dp.add_string(f"{path}/partition", self.mode)
        dp.add_double(f"{path}/spill", -1.0 if getattr(self, "spill", None) is None else self.spill)
        near_band = getattr(self, "near_band", None)
        dp.add_int(f"{path}/near_band", -1 if near_band is None else near_band)
        return dp


def _at_least_zero(what, value, kind=float):
    if value is None:
        return None
    if kind(value) < 0:
        raise ValueError(f"partition {what}: 0 or above, not {value!r}")
    return kind(value)


@dataclass
class Levels(Partition):
    """each level along the curve on its own"""

    mode = "levels"


@dataclass
class Keep(Partition):
    """a regridded level's patches with their data's owner, a new one with the coarser patch's
    under it; spill: no rank over (1 + spill) of its share (None: no spill)"""

    mode = "keep"
    spill: float = None

    def __post_init__(self):
        self.spill = _at_least_zero("spill", self.spill)


@dataclass
class Finest(Partition):
    """every level together where all are known, the finest along the curve, each coarser patch
    with the owner of the fine cells above it; spill as keep's; near_band: the level 0 cells
    within it of level 1 with level 1's owners (None: a particle ghost width)"""

    mode = "finest"
    spill: float = None
    near_band: int = None

    def __post_init__(self):
        self.spill = _at_least_zero("spill", self.spill)
        self.near_band = _at_least_zero("near_band", self.near_band, int)


@dataclass
class Aligned(Partition):
    """every level together where all are known, the coarsest along the curve, each finer
    patch with the owner of most of the coarse cells under it; spill as keep's"""

    mode = "aligned"
    spill: float = None

    def __post_init__(self):
        self.spill = _at_least_zero("spill", self.spill)


MODES = {cls.mode: cls for cls in (Levels, Keep, Finest, Aligned)}


@dataclass
class Decomposition:
    """a line to log at each change of the decomposition, and every `every` steps (0: on change
    only): the file truncated at setup"""

    log: str
    every: int = 0

    def __post_init__(self):
        self.log = str(self.log)
        if not self.log:
            raise ValueError("decomposition log: a path")
        if int(self.every) < 0:
            raise ValueError(f"decomposition every: 0 or above, not {self.every!r}")

    def __call__(self, dp, path=DECOMPOSITION_PATH):
        dp.add_string(f"{path}/log", self.log)
        dp.add_int(f"{path}/every", int(self.every))
        return dp


def partition(mode="levels", **params):
    """the partition spec of mode (levels, keep, finest or aligned), checked here"""
    if mode not in MODES:
        raise ValueError(f"partition: mode one of {list(MODES)}, not {mode!r}")
    from plamn.knobs import made

    return made("partition", MODES[mode], params)


def decomposition(log, **params):
    """the decomposition log's spec: its file, checked here"""
    return Decomposition(log, **params)
