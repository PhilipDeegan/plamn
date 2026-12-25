"""when and how the hierarchy regrids with tagging: Simulation(regridding=ph.regridding(...))
(doc/simulator/knobs.md, input/regrid.hpp). Without one, plamn's defaults: mode "normal", no
pretag, each model's denoise.

    ph.Simulation(..., regridding=ph.regridding(mode="auto", pretag=True))

Not "regrid": pyphare's own Simulation keyword (a string, simulation/AMR/regrid).

A spec called with a dict populator writes itself: spec(dp), AMR/regrid_mode and
AMR/refinement/tagging/{pretag, hybrid_denoise, mhd_denoise}. The mode wins over pyphare's
AMR/regrid."""

from dataclasses import dataclass

MODES = ("normal", "high", "auto")
AMR = "simulation/AMR/"
TAGGING = AMR + "refinement/tagging/"


@dataclass
class Regrid:
    """mode: when levels are regridded, normal (plamn's), high (SAMRAI's regrid points) or auto
    (high's points, only where the tags ask for another hierarchy); pretag: every level's boxes
    from the fields alone at initialization, before any particle; hybrid_denoise, mhd_denoise:
    a model's levels keep a tag only with this many tags in its 3^dim block (None: the model's
    default; the setup checks the range for the dimension)"""

    mode: str = "normal"
    pretag: bool = False
    hybrid_denoise: int | None = None
    mhd_denoise: int | None = None

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"regridding mode: one of {MODES}, not {self.mode!r}")
        if not isinstance(self.pretag, bool):  # a knob refuses with ValueError
            raise ValueError(f"regridding pretag: a bool, not {self.pretag!r}")  # noqa: TRY004
        for name in ("hybrid_denoise", "mhd_denoise"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"regridding {name}: None or an int, 0 or above, not {value!r}")

    def __call__(self, dp):
        dp.add_string(AMR + "regrid_mode", self.mode)
        dp.add_bool(TAGGING + "pretag", self.pretag)
        for name in ("hybrid_denoise", "mhd_denoise"):
            if (value := getattr(self, name)) is not None:
                dp.add_int(TAGGING + name, value)
        return dp


def regridding(**params):
    """the spec from its params (mode, pretag, hybrid_denoise, mhd_denoise), checked here"""
    from plamn.knobs import made

    return made("regridding", Regrid, params)
