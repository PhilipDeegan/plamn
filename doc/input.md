# Input

`inc/plamn/input/`: a simulation as DAOs (mkn.kul's `dao.hpp`: `fields()` the schema, member
initializers the defaults), what the simulator's components are built from. The grid and mesh
refinement are damn's (its `doc/input.md`: `damn::input::Grid`, `Amr`); plamn adds the model's.

| Header | DAOs |
|---|---|
| `population.hpp` | `Profile` (a function of x[, y[, z]], and whether it is a python callable), `Population` |
| `boundaries.hpp` | `Boundaries`: a `Boundary` per face, `x`, `y`, `z` each a `lower` and an `upper` (`boundaries.x.upper`; `[location]` by `core::BoundaryLocation`), its `type` (`none`, `reflective`, `super-magnetofast-inflow`, `open`) and an inflow's state (`density`, `pressure`, `velocity`, `B`). `check` against the grid: a non periodic direction's faces declare one (not none), none past the grid's dimension, an inflow state with and only with an inflow. The dict's `grid/domain_boundaries/<face>` (pyphare's `xupper`: `x.upper`) |
| `diagnostics.hpp` | `Diagnostics`: `format` (`phareh5`, `pharevtkhdf`), `dir`, `overwrite`, `fine_dump_lvl_max`, and a `Diagnostic` each: `type` (`electromag`, `fluid`, `mhd`, `particle`), `quantity`, `timestamps`, `flush_every`, `attributes` (a key and a string or a number). `check`: a quantity each, timestamps finite and 0 or above, a dir when any. The dict's `simulation/diagnostics` (`<type>/<type><n>`, n from 0 until the first missing; one without its `quantity` refused; `filePath`, `mode` overwrite) |
| `log.hpp` | `Log`: where the simulator's `std::cout` goes, `cli`, `null`, `rank_files` (`.log/<rank>.out`). `Simulation::log`, the dict's `simulation/log`: plamn's Python writes it from pyphare's `Simulator(log_to_file=...)` ([simulator/simulator.md](simulator/simulator.md#rank-logs-and-timing)); no environment variable |
| `profiles.hpp` | `profile(f)`: a `Profile` from a function of one point, `f(x)`, `f(x, y)` or `f(x, y, z)`, called at every point the initializers ask for (its arity the dimension, else it throws); `constant(value)`. A C++ input's profiles ([simulator/run.md](simulator/run.md)) |
| `execution.hpp` | `Execution`: how it runs, not what it computes. `threading` (`pools`, `threads_per_pool`, from Python's `threading` knob, `plamn/threads.py`; no environment variable), `tiling` ([simulator/tiling.md](simulator/tiling.md)), `clusters` ([simulator/clusters.md](simulator/clusters.md)), `work_mode`, `cluster_steps`, `groups`, `timeline` ([simulator/work_mode.md](simulator/work_mode.md)). `check`: threads 1 or above, each spec's active mode held and valid. The dict's `simulation/{threading, tiling, clusters, work_mode}`; a tiling or clusters tree without its `mode` refused |
| `coupling.hpp` | `Coupling`: what a hybrid level over an MHD level feeds back, `feedback` (`none`, `sync`, `reflux`, `sync_and_reflux`), `area`, `band_cells`, `reflux`, `pressure`, `mass`, `momentum`, `energy`, `timing` ([coupling.md](simulator/coupling.md)); `check` refuses the pieces not implemented yet (#238). The dict's `AMR/coupling/*`, names as `plamn/coupling.py` writes them |
| `decoupling.hpp` | `Decoupling`: a `OneOf` of `none` and `band` (`band`, < 0 the model's interpolation ghost width + 1; `edge` >= 0) ([decoupling.md](simulator/decoupling.md)). The dict's `AMR/decoupling`: a band tree, whatever is in it, needs both leaves and the mode |
| `electrons.hpp` | `Electrons`: a `OneOf` of closures, `isothermal` (`Te`) |
| `external_field.hpp` | `TimeProfile` (of x[, y[, z]], t), `ExternalField`: a `OneOf` of `dipole` (position, moment, radius) or `user-defined` (A0's functions, with dA0/dt's if it depends on time) |
| `time_stepper.hpp` | `TimeStepper`: `start_time`, `final_time` and `steps`, a `OneOf` of its `Mode`: `constant` (`time_step` and `time_step_nbr`) or `adaptive` (`cfl_wave` required, `cfl_diffusive`, `cfl_particles` 0.5, `fine_level_substeps_max` and `level0_dt_shrink_max` 1000). Every value is set: `constant_steps` builds a constant stepper from two of `time_step`, `time_step_nbr` and `final_time`, deriving the third, and `check` refuses a stepper that is not whole |
| `models.hpp` | `Model` (`hybrid`, `mhd`, `fully_kinetic`). `Simulation::models` (none: the build's) and `max_mhd_level` (levels below it MHD; none: every level if MHD is the only model, else 0, pyphare's default), checked to agree by `mhd_levels` (MHD levels need `mhd`; the fully kinetic model alone, every level its). The dict's `simulation/models`, pyphare's `HybridModel`, `MHDModel` and `FullyKineticModel`; `mhd_possible` whether a level may be MHD before the levels are known |
| `fully_kinetic.hpp` | `FullyKinetic`: `c_over_va` (above 0), `current_filter_passes` (0 or above), `divergence_cleaning` (Marder's coefficient as a fraction of its stability limit, in [0, 1); 0: none), `boundary_cleaning_mask`. The dict's `simulation/fully_kinetic` and, with it, `simulation/{c_over_va, current_filter_passes, divergence_cleaning, boundary_cleaning_mask}`; without it none, the keys left unread (`Reader::unread` lists them, nothing refuses them). `check` refuses a non finite value and `boundary_cleaning_mask` (refinement only); `resolved` checks a C++ input's the same way. `from_dict` refuses `fully_kinetic` without `FullyKineticModel` and the reverse |
| `ohm.hpp` | `Ohm`: resistivity, hyper resistivity and its `HyperMode` (`constant`, or `spatial`: scaled by \|B\| / n and the level) |
| `mhd.hpp` | `Mhd`: `gamma`, `time_integrator` (required: `Euler`, `TVDRK2`, `TVDRK3` or `SSPRK4_5`), `fv_method` (`reconstruction`, `limiter`, `riemann`: none the build's, given they must be it), resistivity, hyper resistivity (needs `hall`) and its `HyperMode`, `hall`. The dict's `algo/fv_method/*` and `algo/time_integrator_type`; the copies pyphare writes for its other operators must agree |
| `regrid.hpp` | `Regrid`: `mode` (`normal` or `high`, [simulator.md](simulator/simulator.md)), `pretag`, `hybrid_denoise` and `mhd_denoise` (the dict's `denoise` where a model's own is not given; none: 2, 4 or 7 by dimension on hybrid levels, 0 on MHD's; at most 3^dim, checked by the setup). The dict's `AMR/regrid_mode` (plamn's), else pyphare's `AMR/regrid`: `always` is `high`, `auto` (pyphare's default) plamn's default |
| `restarts.hpp` | `Restarts`: `dir` (none written when empty), `timestamps`, `elapsed` (wall seconds after setup), `serialized` (pyphare's simulation), `load_path` (the restart to start from). `check`: times finite and 0 or above, only with a dir. The dict's `simulation/restarts` (`filePath`, `write_timestamps`, `elapsed_timestamps`, `serialized_simulation`, `loadPath`) |
| `simulation.hpp` | `Simulation`: name, log, interp_order, time_ratio (a finer level's steps a coarser one's, 1 or above, every level's; none: by the level, the ratio for an MHD level without Hall, its square for hybrid and Hall MHD), init_sync (the totals under a finer level the finer one's at initialization, true), refined_particle_nbr, grid, boundaries, amr (damn's: refinement by boxes or by tagging, its quantities and tag boxes), time_stepper, models, max_mhd_level, mhd (MHD levels need it), mhd_state (`MhdState`: the MHD levels' initial density, velocity, magnetic and pressure profiles, each component; the dict's `mhd_state/*/initializer`; `check` refuses any missing, needed only when a level is MHD and the run is no restart (`restarts.load_path` empty: a restart's levels come from its file)), coupling, decoupling, load balancing, decomposition, regrid, execution, diagnostics, restarts, ohm, ions, electromag, external field, electrons |

`resolved(sim)` sets what is derived (the grid's cells or mesh size, AMR defaults, the first valid
`refined_particle_nbr`) and checks everything, throwing `plamn::input: ...`. `resolved(sim,
mhd_alone)`: for a build with MHD and no hybrid, so that a `sim` naming no models has every level
MHD and its MHD options checked (as `from_dict`'s `mhd_alone`).

## Readers

| Reader | Input |
|---|---|
| C++ | designated initializers, then `resolved` |
| `from_dict.hpp`: `from_dict(dict[, dimension[, mhd_alone]])` | the dict a Python input fills (`simulation/...` paths; `dimension` the simulator's, if the dict gives none, which it must match if it does; `mhd_alone` its build's models, for `models`' default: `algo`'s MHD options read only if a level may be MHD, `input::mhd_possible`): a reader per DAO, `input/dict/*.hpp` (grid, boundaries, time stepper, models, ohm, mhd, coupling and decoupling, execution, diagnostics and restarts, amr, load balancing, decomposition and regrid, population, external field, electrons) over a `dict::Reader`, whose `unread()` lists the dict's leaves not read |
| kul's YAML reader | the DAOs' `fields()` (functions not yet) |

The `Simulator` is built from an `input::Simulation`, kept as `input()`, and keeps no dict. A dict
is read into one by `from_dict` (`make_simulator` does it with the build's dimension and models).
Its components (patches, ions, populations, the particle initializers, the electron closure, the
external field, the initial fields and state, and the options) take it by reference: the input
outlives them, and functions are not copied per patch.

## Tests

`tst/plamn/input/<case>.dict.yaml`: every key two Python inputs write (`tst/plamn/python/
test_input_dict.py` checks they still do, and rewrites them). `tst/plamn/input/test_from_dict.cpp`
reads them and compares with the same simulations written as C++ DAOs, and lists the keys not in
the schema yet.
