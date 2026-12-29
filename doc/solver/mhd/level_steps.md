# An MHD level and its coarser level

`inc/plamn/solver/mhd/level_steps.hpp` holds an MHD level's steps with its coarser level. The
synchronization is the reflux only.

| Step | What |
|---|---|
| `first_step(model, level)` | at the level's first substep in the coarser level's step: its flux sums zeroed |
| `accumulate_flux_sum(model, level, c)` | flux sums `+= c *` the step's fluxes and E (the scheme's Butcher sums), at every point (`accumulateFluxSum`) |
| `synchronize(model, level, t)` | the reflux, below |

## Reflux

1. The coarser level's step fluxes and E under the level are replaced by the level's sums
   (`MHDFluxCoarsener`, `ElectricFieldCoarsener`), and their patch ghosts refilled.
2. The coarser level's step is redone from its old state with them, to t: its patches are seen
   with the states `{old, states[0]}`, so the step runs from `old` into `states[0]`.
3. If the coarser level has a coarser level of its own, its sum is accumulated.

## Level services

`level` is an MHD level (`solver::mhd::MHDLevel`, `solver/mhd/level.hpp`: the hierarchy, the
models, the level number): `per_patch`, `fill_state_ghosts`, `fill_electric_ghosts`, `number`,
`data`, `mesh_size`, `coarser`, `refine`, `coarsen`, `copy`, `old_time`, `time_ratio`, and
`substep_weight` (its last step's share of its coarser level's step). After a regrid moved its
data, `solver::mhd::regridded` (`solver/mhd/regrid.hpp`) refines its new cells and fills its
ghosts.
