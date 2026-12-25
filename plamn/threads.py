"""how many threads a rank runs: Simulation(threading=ph.threading(...)) (doc/simulator/knobs.md).
Without one, a pool of one thread.

    ph.Simulation(..., threading=ph.threading(pools=2, threads_per_pool=2))

A spec called with a dict populator writes itself: spec(dp), under path (default
"simulation/threading"). The pools are damn's, process wide: a simulation's setup reconfigures them
when they differ."""

from dataclasses import dataclass

PATH = "simulation/threading"


@dataclass
class Threading:
    """pools: thread pools, a level's patches a pool each (and the work graphs' workers as many
    threads in all); threads_per_pool: a pool's threads, its patch's tiles. Each 1 or above"""

    pools: int = 1
    threads_per_pool: int = 1

    def __post_init__(self):
        for name in ("pools", "threads_per_pool"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"threading {name}: an int, 1 or above, not {value!r}")

    def __call__(self, dp, path=PATH):
        dp.add_int(f"{path}/pools", self.pools)
        dp.add_int(f"{path}/threads_per_pool", self.threads_per_pool)
        return dp


def threading(**params):
    """the spec from its params (pools, threads_per_pool), checked here"""
    from plamn.knobs import made

    return made("threading", Threading, params)
