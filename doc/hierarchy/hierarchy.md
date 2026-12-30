# Hierarchy

The simulation's levels as data are damn's `damn::amr::cartesian::Hierarchy`, held by the
Simulator, and how a level's boxes become patches its `Shape` (`patch_shape_from`, `layout_of`):
damn's doc/amr/cartesian.md#hierarchy. A level regridded is damn's `damn::mpi::regrid_level`
(doc/amr/regrid.md#a-level-regridded in damn), its links `damn::amr::cartesian::link` with the
model's `Reach` (doc/solver/levels.md).

The hierarchy is model free: which model owns a level is `solver::Models`' (`visit`), what moves
together on a level, by key, the model's (`resources`). The operations across it here are free
functions taking the hierarchy and the models whose data they move:

| Header | Operations |
|---|---|
| `hierarchy/transfers.hpp` | `copy` within a level, `refine` / `coarsen` between levels, `alpha` (a level's time between its coarser level's old and new data) |
| `hierarchy/ghosts.hpp` | `fill_ghosts` (patch borders, then level ghosts), `touch_up_level_ghosts` (B divergence free), `check_set` (debug), `physical_boundaries` |

They go through damn's MPI schedules when there is more than one rank. Tiled fields go through
leased untiled temporaries (damn's doc/amr/leases.md). What a model fills on a level, and in which order,
is the model's: the hierarchy only moves data.

plamn parses its input; damn takes the plain structs (`PatchShape`, `Reach`).

A level's patch data is the model's to make: `solver/levels.hpp` (doc/solver/levels.md).
