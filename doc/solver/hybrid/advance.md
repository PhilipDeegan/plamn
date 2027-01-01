# A hybrid level's step

`inc/plamn/solver/hybrid/advance.hpp` advances a level of the hybrid model over one step. It
also holds the steps the simulator uses to initialize and regrid a level:
the moments, the ion border sums, Ampere and Ohm.

## The step

`plamn::solver::advance(model, level, t, dt)`:

| Stage | What |
|---|---|
| predictor 1 | Faraday with `E` into `emPred.B`, its ghosts at `t + dt`; Ampere, the electrons, Ohm (closure stage `first`) |
| average | `emAvg = (em + emPred) / 2`, its E ghosts at `t + dt / 2` |
| ions moved, domain only | the pushed copies deposited in the updater; level ghosts, border sums, moments |
| predictor 2 | a refined level's moments on its level ghosts from the coarser level at `t + dt`; Faraday with `emAvg.E` into `emPred.B`; Ampere, the electrons, Ohm (closure stage `middle`) |
| average | as above |
| ions moved, all | the particles that left their patch gathered, domains deposited; level ghosts, border sums, moments |
| corrector | the level ghosts' moments as in predictor 2; Faraday with `emAvg.E` into `em.B`; Ampere, the electrons, Ohm (closure stage `last`); `em.E` ghosts at `t + dt` |

### Ampere, the electrons, Ohm

`ampere_ohm` computes J from B (Ampere) on the physical box + 1, which is what Ohm reads, so J
is never exchanged. Then the electrons from the ions and J (Ve, then Pe through the model's
closure: `pressure_level`), then E from Ohm's law, from the ion charge density and flux on the
moment nodes ([ohm_energy.md](../../core/numerics/ohm_energy.md)). The `electromag` template
argument is the `HybridPatch` member holding the B read and the E written: the model's (`em`) or
the predicted one (`emPred`).

### Moving the ions and depositing

As at the level initialization:

1. the particles are pushed: per patch with a thread local copy of the mover (it keeps push
   state: mesh, dt, a buffer), or the level's patches at once, each with its boxing by patch id
   (the boxings, and their device box lists, kept per decomposition);
2. except for the domain only predictor (which deposits its pushed copies in the updater): the
   particles that left their patch go to the patch owning their cell (`gather_leaving`), then
   each patch deposits its domain particles, so every particle is deposited once;
3. the level border's moments: the level ghost particles split from the coarser level at both
   ends of its step are deposited, weighted linearly in time (`1 - alpha` and `alpha`). Each
   level ghost particle is held by one patch and deposited once;
4. the border sums complete every patch's copy of a shared node (`IonPopBorderSum`);
5. the ions' totals from the populations' moments.

Per patch movers push a patch at a time with `gather_leaving` after (`per_patch_then_copy`), and
on host memory deposit a patch's domain and level ghost particles in one task, the border sums
after: in the work mode `distance_first_overlaps` each copy is in flight while the patches run
([work_mode.md](../../simulator/work_mode.md)).

The border sums are the first exchange after the push: time waiting there is mostly other ranks'
longer pushes.

## Level services

`level` is a hybrid level (`solver::hybrid::HybridLevel`, `solver/hybrid/level.hpp`: the
hierarchy, the models, the decomposition log, the level number). After a regrid moved its data,
`solver::hybrid::regridded` (`solver/hybrid/regrid.hpp`) refines its new cells, its ghosts, its
moments and closure state again.

| Call | What |
|---|---|
| `number()` | the level number |
| `data()` | its patch data (`LevelData` of `HybridPatch`) |
| `per_patch_threaded(fn)` | `fn(patch)` for every local patch, on the pool's threads (`fn` touches its patch only, never python) |
| `per_patch_then_copy(fn, how, what)` | `per_patch_threaded(fn)`, then `copy(how, what)`, in the level's work mode ([work_mode.md](../../simulator/work_mode.md)) |
| `copy(how, key)` | damn's copy of a resource key between its patches |
| `fill_magnetic_ghosts(key, t)`, `fill_electric_ghosts(key, t)` | patch ghosts, then level ghosts from the coarser level at `t` |
| `fill_moment_level_ghosts(t)`, `fill_moment_level_ghosts()` | a refined level's ion charge density and flux on its level ghosts from the coarser level at `t`, or its current ones (over an MHD level: its own) |
| `alpha(t)` | `t` within the coarser level's step, in `[0, 1]` |

## Host and device

The field operations run over the level's sets (`damn/amr/level_transform.hpp`), not over the
patches' views, the same code for both memory kinds:

| Operation | How |
|---|---|
| Ampere, Faraday (the step's and the reflux's), Ohm, electrons' Ve | `on_level`: an item per tile (untiled: per patch) from the sets' layouts; device: one launch for the level, host: the items in turn |
| ion totals (`compute_moments`, `ion_moments_of`), average, flux sum, isothermal Pe | `on_regions` / `per_sets`: elementwise over each set's regions (one buffer a field, the free space between patches too); device: a kernel per pass |
| domain deposits | the moments zeroed per sets object, then per patch (the device deposits, or the pools) |

The item lists are `static thread_local` and cleared per call, so nothing is allocated once warm.
