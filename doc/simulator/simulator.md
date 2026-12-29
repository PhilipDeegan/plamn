# Simulator

`inc/plamn/simulator/simulator.hpp`: `plamn::Simulator` is the simulator shell pyphare drives
(times, `initialize` / `advance`) over damn, built from an `input::Simulation` ([../input.md](../input.md)):
a dict's is `input::from_dict`'s, which `make_simulator` calls. Its definitions are split by concern into
`simulator_*.hpp`, included at the end of `simulator.hpp`.

## Models and levels

The models a build enables (`solver/models.hpp`) own the levels: MHD below `max_mhd_level`,
hybrid above. The simulator's own types and members are model free; a model's paths compile only
where the build enables it.

- Level 0 is the domain chopped into patches, partitioned over MPI's ranks by the particles they
  will hold (`damn::amr::partition`).
- Finer levels come from the input's refinement boxes (pyphare's `refinement="boxes"`), fixed for
  the run, or from tagging (`refinement="tagging"`), regridded as the run goes (below).
- Each level's data is a `LevelData` of the model's patches (`HybridPatch`, `MHDPatch`).
  Communication is damn::mpi's, or damn::amr's on one rank.

The `Level` struct holds what is model free: how a level's data moves (neighbours, the map to the
coarser level, the level ghost cells) and the coarser step it subcycles in.

## Initialize

`initialize()` makes the levels in order:

1. the root level from the user's functions;
2. each finer level refined from the coarser one: fields, B made divergence free, particles
   split.

Each level goes through the same phases (made, fields, particles, moments), public on the
simulator to run one by one: `doc/simulator/initialization.md`.

## Advance

`advance()` is the hierarchy stepper's ([timestepper.md](../timestepper/timestepper.md)): level 0's
dt, then damn's time refinement over the levels (`doc/amr/time_refinement.md` in damn). Each
level takes its model's step, `solver::advance` (hybrid:
`solver/hybrid/advance.hpp`). A finer level takes `ratio^2` steps per coarser one where whistler
waves are (hybrid and Hall MHD levels: `dt ~ dx^2`), and `ratio` steps on an MHD level without
Hall (`dt ~ dx`), as PHARE #1658 (`hierarchy::time_ratio`). The input's `time_ratio`
(`Simulation(time_ratio=...)`) overrides that for every level, for experiments. With the constant
dt, a resistive MHD level without Hall takes the coarser dt over `ratio`, while its diffusive bound
shrinks with `dx^2`: the input's dt must be stable there (as in PHARE), or `time_ratio` given, or
the adaptive dt used.

### Level ghosts

Level ghosts are the fine ghosts no fine patch covers.

- E and B are refined from the coarser level, linear in time between its start of step
  (`EM_*_old`) and its end (`EM_*`). B is then made divergence free.
- The populations' moments come from the deposit of level ghost particles, split from the
  coarser level at both ends of its step, weighted linearly in time; those complete the level's
  own nodes. The ion charge density and flux on the level ghost nodes are then refined from the
  coarser level, linear in time (`ions_charge_*_old` to `ions_charge_*`): Ohm reads the node one
  beyond the level, which the level ghost particles' deposits do not complete.
- A level ghost particle lives in one patch, the owner of its cell: the other patches' copies of a
  split are dropped.

### Synchronize

After a finer level's substeps:

1. the fine level's E and moments are coarsened onto the coarser level;
2. the coarser level recomputes B from the time average of the fine E over its substeps (reflux).

## Regrid modes

When levels are regridded, by `simulation/AMR/regrid_mode` (`Simulation(regridding=ph.regridding(mode=...))`):

| Mode | Tagging | Refinement boxes |
|---|---|---|
| `normal` (plamn's) | every `regrid_interval_` level 0 steps, a finer level only when it no longer covers its coarser level's tags or its own come near its edge (below), then only where its boxes changed | never |
| `high` (SAMRAI's) | re-clustered and re-made even with unchanged boxes | re-made with the same boxes, during level 0's first step only |
| `auto` (PHARE's) | at `high`'s points, only where the tags ask for another hierarchy (below), then as `high` from there | as `high` |

`high` follows SAMRAI's `TimeRefinementIntegrator` and `GriddingAlgorithm`: after every
`regrid_interval_`-th substep of a level within its coarser level's step, its finer levels are
re-made, unless the coarser level regrids then too. SAMRAI marks the user's refinement boxes
changed for its first cycle, hence the first step regrids.

In `normal` mode a finer level is kept as it is while it still does its job
(`finer_still_covers_`), its coarser level's tags not even clustered:

- every tag of level ln, grown by `tag_buffer`, lies in level ln + 1 (coarsened), and
- every tag of level ln + 1 (when it can have a finer level), grown by `tag_buffer`, lies at least
  `nesting_buffer` inside it, so that level ln + 2 can follow them.

Otherwise, or with no tag on any rank (the finer levels go), level ln is clustered and regridded
as before. Every rank takes the same decision (an `MPI_Allreduce`). A kept finer level may cover
cells no longer tagged until the next regrid.

`auto` is PHARE's `regrid="auto"` without its cost rule, which weighs measured times (two
identical runs may regrid at different steps). At a regrid point of level k, every level j from k
to the last that can have a finer one is tagged (`amr::probe`, `inc/plamn/amr/regrid_auto.hpp`):
tags within `nesting_buffer` of level j's own edge (not the domain's) are set apart, the rest are
tagged, and outside level j + 1 if no box of it (coarsened, with its periodic images) holds them.
The coarsest level j that needs it is regridded as `high` regrids it (`amr::first_to_rebuild`):

1. a tag outside level j + 1;
2. a tag of level j + 1 near its own edge: level j + 2 cannot follow it, level j + 1 must grow;
3. no tag on level j while level j + 1 exists: the finer levels go;
4. on the finest level, a tag: a new level.

Otherwise the hierarchy is kept. Every rank takes the same decision (`MPI_Allreduce`s).

`high` and `auto` are for `etc/compare/phare` (`auto` its default, PHARE's own). There a regrid
is not a no-op: the level ghost fields are refilled after the synchronization.

## Load balancing: partitions

How a level's patches get their ranks (`level_of_`). The `etc/compare/phare` comparisons keep
`levels`.

| Partition | Ranks |
|---|---|
| `levels` | each level along the Hilbert curve on its own |
| `keep` | where the data is (`damn::amr::keep`): the old level's owners, else the coarser patch's under it, else the curve |
| `finest` / `aligned` | every level together (`damn::amr::decompose`) where all are known: initialization with pretag or tag_boxes, a rebalance. A level alone goes to the owners of the coarser cells under it |

`Simulation(partition=ph.partition(mode, ...))` (`plamn/load_balancing.py`, a class per mode,
or a dict `{"mode": ..., ...}`: [knobs.md](knobs.md)) writes them to
`simulation/AMR/loadbalancing/{partition,spill,near_band}`; without it, `levels`. `spill` (keep,
finest, aligned): no rank over `1 + spill` of its share, `None` (the default) no spill;
`near_band` (finest): level 0's cells within it of level 1 go to level 1's owners, `None` a
particle ghost width.

- `spill >= 0`: after partitioning, no rank holds more than `(1 + spill)` of its share
  (`damn::amr::spill`).
- `near_band`, with `finest`: the level 0 cells about level 1 that its step reads go with level
  1's owners. The default is a particle ghost width, where level 1's level ghost particles split
  from.

## Threading over patches

`HybridLevel::per_patch_threaded` hands patches to damn's thread pools:

- untiled layouts: a patch to the next idle pool, round robin; a pool works one patch at a time;
- tiled layouts: the threads work over tiles inside the kernels.

The function must touch only its patch and never call python. It runs serially with one pool,
and while scope timing is on: phlop's timer is serial, scopes on one thread a rank.

Work over a level's patches at once runs on damn's work graph workers instead
(`damn::core::WorkGraph`), started at setup with as many threads in all as the pools (pools x
threads a pool, the calling thread one of them): the host SoAChunked domain deposit
(`doc/core/numerics/particles_depositor/particles_depositor.md`). Its pieces' time goes to their
patches' busy time in the decomposition log (`busy`). Under scope timing it deposits patch by
patch as above.

## Rank logs and timing

Where `std::cout` goes is the input's `log` (`simulation/log`, `input/log.hpp`), not an
environment variable:

| `log` | Output |
|---|---|
| `rank_files` | `.log/<rank>.out`: pyphare's `Simulator(log_to_file=True)`, its default (plamn makes `.log/` and writes the key) |
| `null` | discarded |
| `cli`, or none given | the terminal: `log_to_file=False` |

With `-DDAMN_LOG_SCOPE_PRINT` (`mkn.py --scope-print`, a build without `NDEBUG`) every scope's
name is printed: a rank stuck in a collective is the one whose file stops.

`PLAMN_SCOPE_TIMING=1` at setup turns on phlop's `DAMN_LOG_SCOPE` timers, a file per rank under
`.phare/timings/` (made by the setup), written when the simulator goes (pyphare's reset;
collective). It stays an environment variable as a performance opt in: the timers change no
result. Read them with
`python3 -m phlop.timing.scope_timer`.

## Work modes

How a hybrid level's patch work and the copy after it run (`simulation/work_mode`,
`ph.work_mode(...)`): [work_mode.md](work_mode.md).

## Level fields

`Simulator::level_field(name, ln)` reads a field over a level, every rank's (collective), for tests
and plots: damn's `LevelFieldBuilder` (`doc/amr/level_field.md` in damn), each patch adding its
field's domain box and values.

- `level_values(name, ln)`: one value per point, in point order, the same for any decomposition
  (the boxes' order is not);
- python: `level_field` returns `(boxes as (lower, upper), values, dual)`;
  `plamn.amr.level_points(boxes)` gives the points (a row each, the values' order),
  `level_points_values(level_field)` the points and values in point order.
