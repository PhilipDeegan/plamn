# Input

`inc/plamn/input/`: a simulation as DAOs (mkn.kul's `dao.hpp`: `fields()` the schema, member
initializers the defaults), what the simulator's components are built from. The grid and mesh
refinement are damn's (its `doc/input.md`: `damn::input::Grid`, `Amr`); plamn adds the model's.

| Header | DAOs |
|---|---|
| `population.hpp` | `Profile` (a function of x[, y[, z]], and whether it is a python callable), `Population` |
| `electrons.hpp` | `Electrons`: a `OneOf` of closures, `isothermal` (`Te`) |
| `external_field.hpp` | `TimeProfile` (of x[, y[, z]], t), `ExternalField`: a `OneOf` of `dipole` (position, moment, radius) or `user-defined` (A0's functions, with dA0/dt's if it depends on time) |
| `time_stepper.hpp` | `TimeStepper`: `start_time`, `final_time` and `steps`, a `OneOf` of its `Mode`: `constant` (`time_step` and `time_step_nbr`) or `adaptive` (`cfl_wave` required, `cfl_diffusive`, `cfl_particles` 0.5, `fine_level_substeps_max` and `level0_dt_shrink_max` 1000). Every value is set: `constant_steps` builds a constant stepper from two of `time_step`, `time_step_nbr` and `final_time`, deriving the third, and `check` refuses a stepper that is not whole |
| `ohm.hpp` | `Ohm`: resistivity, hyper resistivity and its `HyperMode` (`constant`, or `spatial`: scaled by \|B\| / n and the level) |
| `simulation.hpp` | `Simulation`: name, interp_order, refined_particle_nbr, grid, amr, time_stepper, max_mhd_level, load balancing, ohm, ions, electromag, external field, electrons |

`resolved(sim)` sets what is derived (the grid's cells or mesh size, AMR defaults, the first valid
`refined_particle_nbr`, load balancing on with tagging) and checks everything, throwing
`plamn::input: ...`.

## Readers

| Reader | Input |
|---|---|
| C++ | designated initializers, then `resolved` |
| `from_dict.hpp`: `from_dict(dict[, dimension])` | the dict a Python input fills (`simulation/...` paths; `dimension` the simulator's, if the dict gives none, which it must match if it does): a reader per DAO, `input/dict/*.hpp` (grid, time stepper, ohm, amr and load balancing, population, external field, electrons) over a `dict::Reader`, whose `unread()` lists the dict's leaves not read |
| kul's YAML reader | the DAOs' `fields()` (functions not yet) |

The `Simulator` reads its dict once (`from_dict`) into `input()`: patches, ions, populations, the
particle initializers, the electron closure, the external field and the magnetic field's
initialization take it, by reference (the input outlives them; functions are not copied per
patch). The rest still reads the dict.

## Tests

`tst/plamn/input/<case>.dict.yaml`: every key two Python inputs write (`tst/plamn/python/
test_input_dict.py` checks they still do, and rewrites them). `tst/plamn/input/test_from_dict.cpp`
reads them and compares with the same simulations written as C++ DAOs, and lists the keys not in
the schema yet.
