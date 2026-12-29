"""how a patch's tile sets are cut into tiles: Simulation(tiling=ph.tiling(...)), one of the
modes below (doc/simulator/tiling.md). Without one, damn's default: greedy, tiles of 4 to 10
cells.

    ph.Simulation(..., tiling=ph.tiling(max_tile_size=8, greedy_axis="y"))  # greedy: slabs
    ph.Simulation(..., tiling=ph.tiling(mode="fit", max_tile_size=(10, 5, 10)))
    ph.Simulation(..., tiling=ph.tiling(mode="count", counts=(2, 2, 1)))

A spec called with a dict populator writes itself: spec(dp), under path (default
"simulation/tiling")."""

from dataclasses import dataclass

PATH = "simulation/tiling"


def _per_axis(name, values):
    values = list(values) if isinstance(values, (list, tuple)) else [values]
    if not 1 <= len(values) <= 3 or any(int(v) < 1 for v in values):
        raise ValueError(f"tiling {name}: 1 to 3 values above 0, not {values}")
    return [int(v) for v in values]


@dataclass
class Tiling:
    mode = None

    def __call__(self, dp, path=PATH):
        dp.add_string(f"{path}/mode", self.mode)
        return dp


@dataclass
class Greedy(Tiling):
    """max_tile_size tiles wherever possible, a remainder below min_tile_size rebalanced with
    the one before it; only greedy_axis ("x,y,z", any of them) split: "y" gives slabs"""

    mode = "greedy"
    min_tile_size: int = 4
    max_tile_size: int = 10
    min_patch_size_before_split: int = None  # default 2 * min_tile_size
    greedy_axis: str = "x,y,z"

    def __post_init__(self):
        axes = self.greedy_axis.split(",")
        if not axes or any(a not in "xyz" or not a for a in axes) or len(set(axes)) != len(axes):
            raise ValueError(f"tiling greedy_axis: x, y or z, each once, not {self.greedy_axis!r}")
        if not 0 < self.min_tile_size <= self.max_tile_size:
            raise ValueError("tiling: 0 < min_tile_size <= max_tile_size")

    def __call__(self, dp, path=PATH):
        super().__call__(dp, path)
        split = self.min_patch_size_before_split
        dp.add_int(f"{path}/greedy/min_tile_size", int(self.min_tile_size))
        dp.add_int(f"{path}/greedy/max_tile_size", int(self.max_tile_size))
        dp.add_int(
            f"{path}/greedy/min_patch_size_before_split",
            int(2 * self.min_tile_size if split is None else split),
        )
        dp.add_string(f"{path}/greedy/greedy_axis", self.greedy_axis)
        return dp


@dataclass
class Fit(Tiling):
    """the fewest tiles along each axis no longer than its max_tile_size (one value: every axis)"""

    mode = "fit"
    max_tile_size: object = 10

    def __post_init__(self):
        self.max_tile_size = _per_axis("max_tile_size", self.max_tile_size)

    def __call__(self, dp, path=PATH):
        super().__call__(dp, path)
        dp.add_vector_int(f"{path}/fit/max_tile_size", self.max_tile_size)
        return dp


@dataclass
class Count(Tiling):
    """counts tiles along each axis (1: not split), the length spread over them"""

    mode = "count"
    counts: object = 1

    def __post_init__(self):
        self.counts = _per_axis("counts", self.counts)

    def __call__(self, dp, path=PATH):
        super().__call__(dp, path)
        dp.add_vector_int(f"{path}/count/counts", self.counts)
        return dp


MODES = {cls.mode: cls for cls in (Greedy, Fit, Count)}


def tiling(mode="greedy", **params):
    """the spec of mode (greedy, fit or count) from its params, checked here"""
    if mode not in MODES:
        raise ValueError(f"tiling: mode one of {list(MODES)}, not {mode!r}")
    from plamn.knobs import made

    return made("tiling", MODES[mode], params)
