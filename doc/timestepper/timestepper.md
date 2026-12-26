# Time stepper

`inc/plamn/timestepper/timestepper.hpp`: `timestepper::Spec`, the simulation's time steps, from
what pyphare's `timestepper.py` writes in the dict: `simulation/time_step/{mode, value, cfl_wave,
cfl_diffusive, cfl_particles, fine_level_substeps_max, level0_dt_shrink_max}`,
`simulation/final_time` and `simulation/time_step_nbr` (`Spec::FROM`). The `HierarchyStepper`
holds it ([hierarchy_stepper.md](../simulator/hierarchy_stepper.md)).

`cfl_particles` is plamn's own (`core/numerics/stable_dt/particles.hpp`); `plamn/__init__.py`
lets pyphare pass it.

## Modes

| Mode | dt | Time after n steps |
|---|---|---|
| `constant` | the dict's | `start + n * dt`: no rounding accumulated over the steps |
| `adaptive` | from a stable bound (the caller's, given the cfl numbers), never past `final_time` | a Kahan sum of the steps |

`Spec::FROM` chooses the mode's functions once, `Spec`'s function pointers (`constant::` and
`adaptive::` in `timestepper.hpp`), so stepping never asks the mode:

| Function | `constant` | `adaptive` |
|---|---|---|
| `next_dt` | the dict's dt | level 0's stable dt, at most `final_time - t` |
| `level_dt` | the table: level ln's dt its coarser level's over ln's time ratio (dt over the product of the ratios of levels 1 to ln) | level 0 its step's; a finer level its stable dt, at most its coarser level's step |
| `end_step` | `start + n * dt` | the Kahan sum |
| `finished` | `time_step_nbr` steps by this job | `final_time` reached |
| `resumes` | a restart's clock of the same mode and dt | a restart's clock of the same mode |

The stable bounds come through `timestepper::Stable` (a function and its context: the stepper's,
over the ranks, its run stops checked); only `adaptive` calls it.

## Adaptive run stops

The adaptive run throws when:

- a wave speed is not finite;
- a finer level's stable dt is more than `fine_level_substeps_max` times smaller than its coarser
  level's;
- level 0's dt is more than `level0_dt_shrink_max` times smaller than the run's first.

## Restarts

`start` is 0, or a restart's time: the steps are counted from it, so a restart may change dt or
the mode.

A restart of the same mode (and, for `constant`, the same dt: `resumes`) continues the clock as
it was (`timestepper::State`: its start, steps and Kahan compensation), so its times are those of
the run that kept going, bit for bit.

## Stepping

`timestepper::Stepping` (`inc/plamn/timestepper/stepping.hpp`) is where the run is in time, the
`HierarchyStepper`'s: this step's dt, the time, the job's start, the run's and the job's step
counts, the clock the times are counted on, each level's substep count in its coarser level's step,
its substep dts in the last advance and its dt, and the run's first level 0 dt. The `Spec`'s
functions step it.
