"""how a level's patch work and the copy after it run: Simulation(work_mode=ph.work_mode(...)), one
of the modes below (doc/simulator/work_mode.md). Without one, whole_patch.

    ph.Simulation(..., work_mode=ph.work_mode(mode="distance_first_overlaps", timeline="tl"))

A spec called with a dict populator writes itself: spec(dp), under path (default
"simulation/work_mode")."""

from dataclasses import dataclass

PATH = "simulation/work_mode"


@dataclass
class WorkMode:
    """timeline: a directory, each rank's threaded patch work and copies timed into it
    (etc/experiments/work_timeline/analyse.py), in any mode. clusters: a hybrid level's step a
    cluster at a time between its copies (Simulation(clusters=) all or blocks: sets per
    cluster), the same run"""

    mode = None
    timeline: str | None = None
    clusters: bool = False

    def __call__(self, dp, path=PATH):
        dp.add_string(f"{path}/mode", self.mode)
        if self.timeline:
            dp.add_string(f"{path}/timeline", str(self.timeline))
        if self.clusters:
            dp.add_int(f"{path}/clusters", 1)
        return dp


@dataclass
class WholePatch(WorkMode):
    """the level's patch work, then the copy"""

    mode = "whole_patch"


@dataclass
class DistanceFirstOverlaps(WorkMode):
    """the copy in flight while the patch work runs: the patches feeding other ranks first, a
    peer's message sent once its source patches are done, the rest of the copy after"""

    mode = "distance_first_overlaps"


MODES = {cls.mode: cls for cls in (WholePatch, DistanceFirstOverlaps)}


def work_mode(mode="whole_patch", **params):
    """the spec of mode (whole_patch or distance_first_overlaps) from its params, checked here"""
    if mode not in MODES:
        raise ValueError(f"work_mode: mode one of {list(MODES)}, not {mode!r}")
    from plamn.knobs import made

    return made("work_mode", MODES[mode], params)
