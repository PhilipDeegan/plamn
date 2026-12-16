# Hierarchy

`hierarchy/hierarchy.hpp`: the simulation's levels as data, held by the Simulator.

| Member | What |
|---|---|
| `boxes` | damn's hierarchy: each level's patch boxes and their ranks |
| `levels` | each level's links: neighbours, map to the coarser level, level ghost cells; its step within the coarser one |
| `rank`, `n_ranks`, `topology` | the ranks the levels are spread over |
| `level_access` | refine / coarsen accessors, resolved once per patch types (fine, coarse) and pairs |

It is model free: which model owns a level is `solver::Models`' (`visit`), what moves together on
a level, by key, the model's (`resources`). The operations across it are free functions taking the
hierarchy and the models whose data they move:

| Header | Operations |
|---|---|
| `hierarchy/transfers.hpp` | `copy` within a level, `refine` / `coarsen` between levels, `alpha` (a level's time between its coarser level's old and new data) |
| `hierarchy/ghosts.hpp` | `fill_ghosts` (patch borders, then level ghosts), `touch_up_level_ghosts` (B divergence free), `check_set` (debug), `physical_boundaries` |
| `hierarchy/regrid.hpp` | `regrid` (a level's data to its new boxes), `link` (a level's neighbours and coarser map) |

They go through damn's MPI schedules when there is more than one rank. Tiled fields go through
leased untiled temporaries (doc/amr/leases.md). What a model fills on a level, and in which order,
is the model's: the hierarchy only moves data.
