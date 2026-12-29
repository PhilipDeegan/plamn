"""how a level's patches are grouped into clusters, worked on together (a copy's receiving tile
sets): Simulation(clusters=ph.clusters(...)), one of the modes below (doc/simulator/clusters.md).
Without one, each patch its own.

    ph.Simulation(..., clusters=ph.clusters(mode="all"))
    ph.Simulation(..., clusters=ph.clusters(mode="blocks", cells=64))  # 64^dim cells a cluster

A spec called with a dict populator writes itself: spec(dp), under path (default
"simulation/clusters")."""

from dataclasses import dataclass

PATH = "simulation/clusters"


@dataclass
class Clusters:
    mode = None

    def __call__(self, dp, path=PATH):
        dp.add_string(f"{path}/mode", self.mode)
        return dp


@dataclass
class Patch(Clusters):
    """each patch its own cluster"""

    mode = "patch"


@dataclass
class All(Clusters):
    """every patch of the level in one cluster"""

    mode = "all"


@dataclass
class Blocks(Clusters):
    """blocks of cells^dim of the level's cells, a patch's the one its lower corner is in"""

    mode = "blocks"
    cells: int = 64

    def __post_init__(self):
        if int(self.cells) < 1:
            raise ValueError(f"clusters blocks cells: above 0, not {self.cells!r}")

    def __call__(self, dp, path=PATH):
        super().__call__(dp, path)
        dp.add_int(f"{path}/blocks/cells", int(self.cells))
        return dp


@dataclass
class Coupling(Clusters):
    """two clusters: the patches the finer level reads (its boxes coarsened, grown by the
    coupling band and margin more cells), then the rest. margin: how far the rest's lag may
    spoil the first cluster's values; None: lag's stages (or a phase's). lag: the stages the rest
    holds back until the finer level has stepped, the first's alone meanwhile. retune: every
    retune coarse steps one in lockstep and one lagged, timed, the faster kept (0: always lagged)"""

    mode = "coupling"
    margin: int | None = None
    lag: int = 0
    retune: int = 0

    def __post_init__(self):
        if self.margin is not None and int(self.margin) < 0:
            raise ValueError(
                f"clusters coupling margin: 0 or above, not {self.margin!r}"
            )

    def __call__(self, dp, path=PATH):
        super().__call__(dp, path)
        if self.margin is not None:
            dp.add_int(f"{path}/coupling/margin", int(self.margin))
        if not 0 <= int(self.lag) <= 9:
            raise ValueError(f"clusters coupling lag: 0 to 9 stages, not {self.lag!r}")
        if self.lag:
            dp.add_int(f"{path}/coupling/lag", int(self.lag))
        if int(self.retune) < 0 or int(self.retune) == 1:
            raise ValueError(
                f"clusters coupling retune: 0 (off) or 2 and above, not {self.retune!r}"
            )
        if self.retune:
            dp.add_int(f"{path}/coupling/retune", int(self.retune))
        return dp


MODES = {cls.mode: cls for cls in (Patch, All, Blocks, Coupling)}


def clusters(mode="patch", **params):
    """the spec of mode (patch, all, blocks or coupling) from its params, checked here"""
    if mode not in MODES:
        raise ValueError(f"clusters: mode one of {list(MODES)}, not {mode!r}")
    from plamn.knobs import made

    return made("clusters", MODES[mode], params)
