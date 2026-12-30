# Fully kinetic model

`inc/plamn/solver/fully_kinetic/model.hpp`: `FKModel<opts>`, the fully kinetic model of a
simulation, its patch data per level number ([patch.md](../../models/fully_kinetic/patch.md)).
Empty if the build does not enable it (`SimOpts::fully_kinetic`, `has_fk_v`).

The model is alone in its build: no hybrid or MHD levels (`Models` static_asserts it), every level
its. On one level for now: `Models::set_levels` refuses `max_nbr_levels` above 1.

`FKModel::from(sim)` takes the input's `fully_kinetic` ([input.md](../../input.md)) and splits the
populations by species (`FKSpecies::of`).

Build one with `./mkn.py --fully-kinetic` (modules `plamn_cpp_fk_<dim>_<interp>_<layout>_<allocator>`).

The step: [advance.md](advance.md).
