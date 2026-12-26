# Time stepper

The Simulator's levels are stepped by damn's `damn::amr::Stepper` (`doc/amr/stepper.md` in damn):
its constant and adaptive modes, the adaptive run stops, the clock a restart continues.

`inc/plamn/timestepper/timestepper.hpp` makes its `StepSpec` from what pyphare's `timestepper.py`
writes in the dict: `simulation/time_step/{mode, value, fine_level_substeps_max,
level0_dt_shrink_max}`, `simulation/final_time` and `simulation/time_step_nbr` (`spec_from`). The
CFL numbers, `simulation/time_step/{cfl_wave, cfl_diffusive, cfl_particles}` (`cfl_from`), are the
Simulator's: its ops' `bound(ln)` is level `ln`'s stable dt by its model with them (hybrid:
whistler, particles; MHD: fast + Hall, diffusive), over the ranks.

`cfl_particles` is plamn's own (`core/numerics/stable_dt/particles.hpp`); `plamn/__init__.py`
lets pyphare pass it.

The Simulator's ops (`Simulator::StepOps`) are the stepper's: `advance(ln, step)`, a level's step
by its model, and the step boundaries, `prepare_step`, `first_step`, `last_step`, `synchronize`,
`after_step` ([level_steps.md](../solver/hybrid/level_steps.md)). The Simulator's `advance()`
rebalances, has the stepper advance, then regrids and samples the decomposition at their
intervals.
