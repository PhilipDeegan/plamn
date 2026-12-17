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

MODES = ("levels", "keep", "finest", "aligned")


@dataclass
class Partition:
    """mode: levels (each level along the curve), keep (where the data is), finest / aligned
    (every level together where all are known); spill >= 0: no rank over (1 + spill) of its
    share; near_band >= 0, with finest: the level 0 cells about level 1 with level 1's owners
    (else a particle ghost width)"""

    mode: str = "levels"
    spill: float = -1.0
    near_band: int = -1

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"partition mode: one of {MODES}, not {self.mode!r}")

    def __call__(self, dp, path=PARTITION_PATH):
        dp.add_string(f"{path}/partition", self.mode)
        dp.add_double(f"{path}/spill", float(self.spill))
        dp.add_int(f"{path}/near_band", int(self.near_band))
        return dp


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
    return Partition(mode, **params)


def decomposition(log, **params):
    """the decomposition log's spec: its file, checked here"""
    return Decomposition(log, **params)
