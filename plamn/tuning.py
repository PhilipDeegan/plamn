"""the run's performance settings: Simulation(tuning=ph.tuning(...))
(doc/simulator/knobs.md#tuning). Without one, each its default. Process wide: a simulation's
setup sets them.

    ph.Simulation(..., tuning=ph.tuning(gpu_warp_cell_min_ppc=0))

A spec called with a dict populator writes itself: spec(dp), under path (default
"simulation/tuning"), only what is given."""

import math
from dataclasses import dataclass

PATH = "simulation/tuning"

TILE_DEPOSITS = ("shared_all", "shared_one", "global")


@dataclass
class Tuning:
    """over_alloc: a chunked particle array's gaps, a fraction of its border cells' particles
    (0 or above; none: the layout's); chunk_border: a chunked domain array's border cells'
    weight in its gaps, 1 inside (1 or above; 3); stream_threads: host threads for the per
    patch GPU steps (1 or above; 1); gpu_tile_deposit: a GPU tile deposit's staging forced,
    shared_all, shared_one or global (none: the fewest passes that fit); gpu_warp_cell_min_ppc:
    a GPU deposit's particles a shell cell from which a warp deposits a cell (0 or above; 16);
    settle_threads: threads settling the moved particles beside the solver (0: on the solver's
    thread; none: every worker but one)"""

    over_alloc: float | None = None
    chunk_border: float | None = None
    stream_threads: int | None = None
    gpu_tile_deposit: str | None = None
    gpu_warp_cell_min_ppc: int | None = None
    settle_threads: int | None = None

    def __post_init__(self):
        def number(name, low, kind, kind_name):
            value = getattr(self, name)
            if value is None:
                return
            if (
                isinstance(value, bool)
                or not isinstance(value, kind)
                or not math.isfinite(value)
                or value < low
            ):
                raise ValueError(
                    f"tuning {name}: {kind_name}, finite, {low} or above, not {value!r}"
                )

        number("over_alloc", 0, (int, float), "a number")
        number("chunk_border", 1, (int, float), "a number")
        number("stream_threads", 1, int, "an int")
        number("gpu_warp_cell_min_ppc", 0, int, "an int")
        number("settle_threads", 0, int, "an int")
        if (
            self.gpu_tile_deposit is not None
            and self.gpu_tile_deposit not in TILE_DEPOSITS
        ):
            raise ValueError(
                f"tuning gpu_tile_deposit: one of {TILE_DEPOSITS}, not {self.gpu_tile_deposit!r}"
            )

    def __call__(self, dp, path=PATH):
        for name in ("over_alloc", "chunk_border"):
            if (value := getattr(self, name)) is not None:
                dp.add_double(f"{path}/{name}", float(value))
        for name in ("stream_threads", "gpu_warp_cell_min_ppc", "settle_threads"):
            if (value := getattr(self, name)) is not None:
                dp.add_int(f"{path}/{name}", value)
        if self.gpu_tile_deposit is not None:
            dp.add_string(f"{path}/gpu_tile_deposit", self.gpu_tile_deposit)
        return dp


def tuning(**params):
    """the spec from its params (over_alloc, chunk_border, stream_threads, gpu_tile_deposit,
    gpu_warp_cell_min_ppc, settle_threads), checked here"""
    from plamn.knobs import made

    return made("tuning", Tuning, params)
