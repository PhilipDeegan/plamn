# A hybrid level and its coarser hybrid level

`inc/plamn/solver/hybrid/level_steps.hpp` holds what happens between a hybrid level and its
coarser hybrid level around the finer level's substeps. damn's time refinement calls them, through
the hierarchy stepper's ops ([timestepper.md](../../timestepper/timestepper.md)).

## Hooks

| Hook | When | What |
|---|---|---|
| `prepare_step` | a step's start | old E, B, ion charge density and flux = the current ones (the finer level's time interpolation, reflux), in one level copy |
| `first_step` | the coarser level is at the end of its step | the finer level's new level ghost particles, split from the coarser level's domain particles; the reflux sums zeroed |
| `last_step` | the finer level reached the coarser one | the new level ghost particles become the old ones |
| `synchronize` | both levels at t | the finer level onto the coarser one (below) |

Level ghost particles live in one patch, their cell's owner: after a split, the other patches'
copies are dropped (`own_level_ghosts`).

## Level ghost particles over a coarser step

A patch holds three level ghost arrays: **old** and **new**, populations split from the coarser
level's domain particles, and **current** (`levelGhostParticles`), the one pushed.

| When | old | new | current |
|---|---|---|---|
| a level made: initialization, regrid, restart, spawn | split from the coarser level now, its unowned copies dropped | cleared | a copy of old |
| `first_step` (the coarser level's step done) | as was | cleared, split from the coarser level at its step's end, its unowned copies dropped | as was |
| each substep | as was | as was | pushed in place (the predictor pushes copies, the arrays unchanged) |
| `last_step` | the new one | cleared | a copy of old: the pushed particles replaced, all of them |

- Moments: `deposit_level_ghosts` deposits old weighted `1 - alpha` and new weighted `alpha`.
  Current is never deposited.
- After current's push: a particle in the patch's domain joins its domain particles, in another
  patch's cell a patch ghost, outside the ghost box deleted; one still in the level ghost layer
  stays, until `last_step` or a regrid replaces the array.
- So old and new are written whole by a split (and the drops after it): where a particle is
  inserted (its cell's owner, a tiled layout's clamp) matters there. Current's particles staying in
  the ghost layer are only kept for the next substep's push, which reads the fields wherever they
  are: they need no particular place (SoAChunkedWinTS: they stay in the tile holding them while
  within its halo, beyond it they go to the tile owning their cell).

## Synchronization

1. E and the total ion charge density and flux are coarsened onto the coarser level. The
   populations' moments, the mass density and the bulk velocity stay the coarser level's own.
2. The closure's part (polytropic: Pe).
3. Reflux: the coarser `Eavg` under the fine level becomes the fine level's time average of E
   (`EM_fluxSum_E`), and the coarser level's B is recomputed from its old B by Faraday over its
   step; then its B ghosts are refilled.
4. A coarser level that is itself refined accumulates its share of its own coarser level's
   reflux.
5. The coarser level's E and moment ghosts are refilled after the coarsening.

The finest level accumulates its share of the coarser level's reflux per substep
(`accumulate_flux_sum`): the time average of E over its substeps. Coarser finer levels
accumulate theirs when synchronized.

## Level services

Besides those listed in [advance.md](advance.md):

| Call | What |
|---|---|
| `refine(op, region, pairs)` | from the coarser level into this one |
| `coarsen(op, pairs)` | from this level onto the coarser one |
| `coarser()` | the coarser level's services |
| `coarse_dt()` | the coarser level's step this level subcycles in |
| `time_ratio()` | the coarser level's dt over a new level's first substep |
| `substep_weight()` | this level's last step's share of its coarser level's step |

Initialization (`initialize.hpp`) also uses `check_set(key, where)` (debug: throws if a ghost of
`key` was not filled) and `mesh_size()`.
