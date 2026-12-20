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
    cluster), the same run. groups: (finer, coarse) worker threads, the patch work of the finer
    levels' first, then of level 0 (the main thread drives them: copies, MPI); steal: a group's
    threads take the other's tasks when they have none; quantum: patches a task of level 0's
    stages held back (clusters coupling lag), 0: by weight, 4 tasks a worker; segments: their
    copies run after each step of the finer level (the same points on every rank), 0: by cost
    over the finer steps; chunks: (finer, coarse) tasks a worker of the finer levels' patch work
    and of level 0's (patches of about equal weight), 0: a task a patch"""

    mode = None
    timeline: str | None = None
    clusters: bool = False
    groups: tuple | None = None
    steal: bool = True
    quantum: int = 0
    segments: int = 0
    chunks: tuple = (0, 0)

    def __call__(self, dp, path=PATH):
        dp.add_string(f"{path}/mode", self.mode)
        if self.timeline:
            dp.add_string(f"{path}/timeline", str(self.timeline))
        if self.clusters:
            dp.add_int(f"{path}/clusters", 1)
        if self.groups is not None:
            finer, coarse = (int(n) for n in self.groups)
            if finer < 1 or coarse < 0:
                raise ValueError(
                    f"work_mode groups: (finer >= 1, coarse >= 0), not {self.groups}"
                )
            if int(self.segments) < 0:
                raise ValueError(f"work_mode segments: 0 or above, not {self.segments}")
            if int(self.quantum) < 0:
                raise ValueError(f"work_mode quantum: 0 or above, not {self.quantum}")
            dp.add_int(f"{path}/groups/finer", finer)
            dp.add_int(f"{path}/groups/coarse", coarse)
            dp.add_int(f"{path}/groups/steal", int(bool(self.steal)))
            dp.add_int(f"{path}/groups/quantum", int(self.quantum))
            dp.add_int(f"{path}/groups/segments", int(self.segments))
            finer_chunks, coarse_chunks = (int(c) for c in self.chunks)
            if finer_chunks < 0 or coarse_chunks < 0:
                raise ValueError(
                    f"work_mode chunks: (finer, coarse) >= 0, not {self.chunks}"
                )
            dp.add_int(f"{path}/groups/chunks/finer", finer_chunks)
            dp.add_int(f"{path}/groups/chunks/coarse", coarse_chunks)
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
