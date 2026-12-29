# Hierarchy

`hierarchy/hierarchy.hpp`: the simulation's levels as data, held by the Simulator.

| Member | What |
|---|---|
| `boxes` | damn's hierarchy: each level's patch boxes and their ranks |
| `levels` | each level's links (`damn::amr::cartesian::Links`: neighbours, map to the coarser level, level ghost cells); its step within the coarser one |
| `rank`, `n_ranks`, `topology` | the ranks the levels are spread over |
| `level_access` | refine / coarsen accessors, resolved once per patch types (fine, coarse) and pairs |

It is model free: which model owns a level is `solver::Models`' (`visit`), what moves together on
a level, by key, the model's (`resources`). The operations across it are free functions taking the
hierarchy and the models whose data they move:

| Header | Operations |
|---|---|
| `hierarchy/transfers.hpp` | `copy` within a level, `refine` / `coarsen` between levels, `alpha` (a level's time between its coarser level's old and new data) |
| `hierarchy/ghosts.hpp` | `fill_ghosts` (patch borders, then level ghosts), `touch_up_level_ghosts` (B divergence free), `check_set` (debug), `physical_boundaries` |
| `hierarchy/regrid.hpp` | `regrid` (a level's data to its new boxes), `link` (a level's links: `damn::amr::cartesian::link` with the model's `Reach`) |
| `hierarchy/shape.hpp` | `patch_shape_from` (the input's patch sizes), `layout_of` (a patch's layout from its box) |

They go through damn's MPI schedules when there is more than one rank. Tiled fields go through
leased untiled temporaries (damn's doc/amr/leases.md). What a model fills on a level, and in which order,
is the model's: the hierarchy only moves data.

## Shape

`hierarchy/shape.hpp`'s `Shape`: how a level's boxes become patches, set up from the input.

| Member | What |
|---|---|
| `patches` | damn's `cartesian::PatchShape` (doc/amr/decompose.md in damn), from `patch_shape_from`: `largest_patch_size`, else the domain and each level's domain a patch's bound; `smallest_patch_size`, else damn's default |
| `tiling`, `clusters` | `simulation/tiling`, `simulation/clusters`: every layout points at them |
| `planned` | levels decomposed together where every level's boxes are known (initialization with pretag or tag boxes, rebalance), taken by `damn::amr::decompose_level`, then cleared |

plamn parses its input; damn takes the plain structs (`PatchShape`, `Reach`).

A level's patch data is the model's to make: `solver/levels.hpp` (doc/solver/levels.md).
