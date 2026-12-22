"""a level's cells decoupled from its finer level, chopped apart from the coupled ones:
Simulation(decoupling=ph.decoupling(...)), one of the modes below (doc/simulator/decoupling.md).
Without one, none.

    ph.Simulation(..., decoupling=ph.decoupling(mode="band"))  # the model's ghost width + 1
    ph.Simulation(..., decoupling=ph.decoupling(mode="band", band=3, edge=4))

A spec called with a dict populator writes itself: spec(dp), under path (default
"simulation/AMR/decoupling")."""

from dataclasses import dataclass

PATH = "simulation/AMR/decoupling"


@dataclass
class Decoupling:
    mode = None

    def __call__(self, dp, path=PATH):
        dp.add_string(f"{path}/mode", self.mode)
        return dp


@dataclass
class NoDecoupling(Decoupling):
    """every patch as chopped, none told apart"""

    mode = "none"


@dataclass
class Band(Decoupling):
    """coupled: a level's cells within band cells of its finer level's boxes, coarsened (what the
    finer level reads; None: the model's interpolation ghost width + 1); edge: the cells around
    them where stale in-step ghosts from the decoupled cells stop (the ghost reach times the
    in-step exchanges; 0: none)"""

    mode = "band"
    band: int = None
    edge: int = 0

    def __post_init__(self):
        if self.band is not None and int(self.band) < 0:
            raise ValueError(f"decoupling band: 0 or above, not {self.band!r}")
        if int(self.edge) < 0:
            raise ValueError(f"decoupling edge: 0 or above, not {self.edge!r}")

    def __call__(self, dp, path=PATH):
        super().__call__(dp, path)
        dp.add_int(f"{path}/band/band", -1 if self.band is None else int(self.band))
        dp.add_int(f"{path}/band/edge", int(self.edge))
        return dp


MODES = {cls.mode: cls for cls in (NoDecoupling, Band)}


def decoupling(mode="none", **params):
    """the spec of mode (none or band) from its params, checked here"""
    if mode not in MODES:
        raise ValueError(f"decoupling: mode one of {list(MODES)}, not {mode!r}")
    from plamn.knobs import made

    return made("decoupling", MODES[mode], params)
