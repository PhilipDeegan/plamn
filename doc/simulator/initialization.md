# Initialization in phases

A hybrid level is initialized in four phases, in order (`inc/plamn/simulator/simulator_levels.hpp`,
the hybrid model's pieces in `inc/plamn/solver/hybrid/initialize.hpp`):

| Phase | `InitFrom::functions` | `InitFrom::coarser` |
|---|---|---|
| `make_level(ln, boxes)` | the level's patches over `boxes`, decomposed | the same |
| `init_fields(ln, from)` | B (and E, to be replaced) from the input's functions, their ghosts; level 0 only | a hybrid coarser level: B and E refined, B made divergence free, their ghosts. An MHD one: B from its state (`doc/simulator/coupling.md`) |
| `init_particles(ln, from)` | each population's domain particles from its initializer (the Maxwellian load) | a hybrid coarser level: split from its particles. An MHD one: spawned from its primitives |
| `init_moments(ln)` | the moments from the particles, then the closure's state from the input, then E from Ohm's law | the same, E refined kept (J from B). Over an MHD level: no closure state, E from Ohm's law |

On a refined level `init_particles` also makes the level ghost particles, from the coarser level
whatever `from` is: split from a hybrid level's particles, or spawned from an MHD level's state.
Its moments include them.

A level is made once the level under it has its moments: refining, tagging and the level ghosts
read that level. The phases throw out of order. `reset_init()` drops a failed attempt's levels and
phases, to begin again from level 0. `finish_init()` follows the last level: the totals
under each finer level coarsened from it (`rebuild_moments_`), every level's old fields at the
start, the steps and the first dt, the external field.

`initialize()` runs the phases: level 0 from the functions, each finer level (`refinement_boxes`,
or tagged from the level under it) from the coarser one, then `finish_init()`. A level a regrid
makes later is refined from the coarser one the same way (its closure's state refined from the
coarser level's, not the input's).

With the `finest` and `aligned` partitions every level of the initial hierarchy is decomposed
together before the first is made: their boxes must all be known then (pretag, tag boxes). With
decoupling (`doc/simulator/decoupling.md`), any partition, refinement boxes too.

## On the thread pools

From the functions, the patches run on damn's pools (`per_patch_threaded`: whole patches, serial
under scope timing or with one pool). So do a level's patches as it is made (their data built at
once, `damn::amr::allocate_concurrently`), its tagging, and the transfers between levels and
patches (refine, coarsen, copies): damn's `fan_out`, on the work groups' executor if there is one
(`execution.groups`), else on the pools (`ThreadPool::fan_out_run`, not under scope timing). Their
number and threads are the input's:
`Simulation(threading=ph.threading(pools=2, threads_per_pool=2))` ([knobs.md](knobs.md)). A python profile holds the GIL, so it is never called from a
pool, unless python is free threaded with its GIL off: then the modules are built free threaded
(`mkn.py` passes `-DNB_FREE_THREADED` when the Python it builds for is free threaded), the dict's profiles count
as C++ ones (`python3::gil_on`, checked when the simulator is made), each call attaching its
thread, and `initialize`, `init_fields` and `init_particles` run detached from the interpreter.
That simulator's profiles are then called from several threads at once, so each must be safe to
call so (a pure function of its coordinates is), and return a result of its own: an array it
fills again on its next call can be overwritten by another thread's call before plamn has
copied it. A simulator is for one python thread at a time: another thread may run python
meanwhile, but not call into the same simulator. With the GIL on when the simulator is made,
nothing changes: its profiles are called one at a time on the calling thread, which holds the GIL
throughout, as on a python with a GIL. Otherwise:

- `init_fields`: B's patches on the pools when every B profile is C++, else one after the other.
- `init_particles`: the Maxwellian load is in two (`MaxwellianParticleInitializer::prepare`, the
  profiles over a patch, then `draw`). With a python profile every patch is prepared on the calling
  thread first, and the draws run on the pools; else each patch prepares and draws on the pools.

The draws are keyed by cell (seed, population, level, global cell), so the particles are the same
bits on any number of pools and threads (`tst/plamn/python/test_threaded_init.py`). A dict's
profiles are python's (`input/dict/reader.hpp`); C++ ones come with an `input::Simulation` built in C++, which the `Simulator` takes as
it takes a dict's.
