"""what a model boundary feeds back (the hybrid level over an MHD level into it):
Simulation(coupling=ph.coupling(...)), its mode the feedback, its pieces below
(doc/simulator/coupling.md, inc/plamn/simulator/coupling_spec.hpp). Without one, none.

    ph.Simulation(..., coupling=ph.coupling(mode="sync"))
    ph.Simulation(..., coupling=ph.coupling(mode="reflux", area="level", pressure="tensor"))

A spec called with a dict populator writes itself: spec(dp), under path (default
"simulation/AMR/coupling"). The names are checked here, what is not built yet by the simulator."""

from dataclasses import dataclass, fields

PATH = "simulation/AMR/coupling"

# each piece's names, as coupling_spec.hpp reads them (its default first)
CHOICES = {
    "mode": ("none", "sync", "reflux", "sync_and_reflux"),
    "area": ("boundary", "band", "level"),
    "reflux": ("redo_step", "band_correction"),
    "pressure": ("trace", "tensor", "three_halves"),
    "mass": ("moments", "particle_crossings"),
    "momentum": ("with_pe", "without_pe"),
    "energy": ("poynting_enthalpy", "none"),
    "timing": ("end_of_substep", "substep_average"),
}


@dataclass
class Coupling:
    """mode: the feedback, none, sync (every cell under the hybrid level), reflux, or both; area:
    where a reflux acts (band: band_cells coarse cells along the level's border); reflux,
    pressure, mass, momentum, energy, timing: the pieces fed back (coupling.md)"""

    mode: str = "none"
    area: str = "boundary"
    band_cells: int = 1
    reflux: str = "redo_step"
    pressure: str = "trace"
    mass: str = "moments"
    momentum: str = "with_pe"
    energy: str = "poynting_enthalpy"
    timing: str = "end_of_substep"

    def __post_init__(self):
        for name, choices in CHOICES.items():
            if getattr(self, name) not in choices:
                raise ValueError(f"coupling {name}: one of {choices}, not {getattr(self, name)!r}")
        self.band_cells = int(self.band_cells)
        if self.band_cells < 1:
            raise ValueError(f"coupling band_cells: at least 1, not {self.band_cells}")

    def __call__(self, dp, path=PATH):
        dp.add_string(f"{path}/feedback", self.mode)
        dp.add_int(f"{path}/band_cells", self.band_cells)
        for f in fields(self):
            if f.name not in ("mode", "band_cells"):
                dp.add_string(f"{path}/{f.name}", getattr(self, f.name))
        return dp


def coupling(mode="none", **params):
    """the spec of feedback mode (none, sync, reflux or sync_and_reflux), checked here"""
    from plamn.knobs import made

    return made("coupling", Coupling, {"mode": mode, **params})
