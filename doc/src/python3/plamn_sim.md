# Simulator modules

`src/python3/plamn_sim.cpp` builds a `plamn_cpp_<id>` module: one simulator build permutation,
as pyphare's `cpp_<id>` modules.

`make_simulator(dict)` returns a `Simulator`. `dict` is the `plamn_etc.Dict` that pyphare filled,
handed over by pyphare as the "hierarchy" (`plamn.etc.make_hierarchy` returns it). It is read
into an `input::Simulation` (`input::from_dict`, with the build's dimension and models), which the
simulator is built from: the simulator keeps no dict.

## Reset

Each module has its own damn (its threads, its pools): python loads modules apart (`RTLD_LOCAL`).
On import a module adds its `plamn::reset` to `plamn_etc`, whose `MpiLifeCycle.reset` (pyphare
calls it between simulations) and `finalize` (before `MPI_Finalize`) reset `plamn_etc` and every
loaded module (damn's `doc/core/reset.md`).

## The permutation

`./mkn.py` writes it per module, `bin/gen/<module>/plamn_sim_opts.hpp`, first on the include
path: `plamn::python3::sim_opts`, the `SimOpts` (dimension, interpolation order (0: no hybrid
model), refined particle number, particle layout, allocator, MHD reconstruction, slope limiter,
Riemann solver (`MHDOff`: no MHD model)), and `PLAMN_SIM_MODULE`, the module's name (a macro:
`NB_MODULE` takes a token). `src/python3/default/plamn_sim_opts.hpp`, 1D AoSMapped CPU, is the
same for builds without it (`res/ci/compile_db.py`'s, given `-Isrc/python3/default`).

A model's bindings exist only where the build enables it: the hybrid levels' particles, for
example, are a template, so a build without the hybrid model never instantiates them.
