# Restarts

Restarts are written and loaded as pyphare's `restart_options` declare them
(`simulation/restarts` in the dict, read into `input::Restarts`: [input.md](../input.md)).
`inc/plamn/restarts/`:

| Header | |
|---|---|
| `restarts.hpp` | `Restarts` (where they go, when, the one to load): `setup` from the input's, checked; `due` |
| `paths.hpp` | `<dir>/<time>/restart.h5` |
| `header.hpp` | `Header`: the `/restart` attributes, `write`, `read` |
| `levels.hpp` | `write_levels`, `read_levels`: each level by its model, the clustered boxes |

The Simulator conducts them (`simulator_restarts.hpp`): it gathers the header from its parts
(the stepping, the load balancer's check), allocates each level as it is read, then rebuilds what
it holds between steps.

## When

- written by `dump_restarts` at `write_timestamps`, or once every `elapsed_timestamps` seconds of
  wall time after setup (rank 0's clock, so every rank decides the same);
- only between steps, so every level is at the same time;
- loaded by `initialize()` when `loadPath` is set.

## The file

`<filePath>/<time {:021.10f}>/restart.h5`: one file, every rank writing its own patches.

| Group | What |
|---|---|
| `/restart` | time, step, dt, levels, ranks, the serialized simulation, the rebalance state, the timestepper's and the substeps' split state |
| `/level<ln>` | a `damn::hdf5` checkpoint of `EM_B_*`, `EM_E_*`, each population's domain particles and moments |
| `/clustered<ln>` | the boxes the level was clustered to |

A restart without the timestepper or split state (an older one, or one dumped before any step)
starts those afresh from its time.

## What is stored

Only what the next step needs and cannot rebuild bit for bit:

- B and E;
- the populations' moments with their ghosts: a refined level's level ghosts were filled from the
  coarser level before its synchronization, and the moments' border sums and coarsenings come in
  an order a fresh deposit does not repeat;
- the domain particles.

A patch's particles are stored as the patch's, whatever holds them. Tiles of chunked arrays
(SoAChunkedWinTS) are stored as one chunked array over the patch: each tile's chunks of its own
cells copied whole, column by column, before writing (counts per cell with the columns, as
SoAChunked), and taken back by the tiles owning their cells after loading
(`models::with_restart_data`). The tiles are not in the file, so the tile size may change across
a restart (the simulation's `tiling`: doc/simulator/tiling.md); the patches may not.

The total moments, J, the old copies and the level ghost particles are rebuilt after loading.

Loading needs the ranks that wrote the restart: the same decomposition.
