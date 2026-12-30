# Decomposition log

`load_balancer::record` (`inc/plamn/load_balancer/record.hpp`) records what the running hierarchy's
decomposition costs, for load balancing work: a line of damn's decomposition log
(`damn::mpi::record`; damn's doc/amr/decomposition_log.md has the line's keys).

`Simulation(decomposition=ph.decomposition(path, every=0))` (`plamn/load_balancing.py`, written
to `simulation/AMR/decomposition/{log,every}`) names a file, truncated at setup
(`damn::mpi::open_log`), to which rank 0 writes one JSON line per event.

Writing a line is collective: the weights are summed over the ranks, so every rank calls it at
the same points.

## Events

| Event | When |
|---|---|
| `init` | after initialize (regrids while initializing make no line of their own) |
| `regrid` | after a regrid that changed some level's boxes or owners |
| `rebalance` | after a rebalance that changed them |
| `sample` | every `every` steps (0: none), changed or not, since the particles move |

## plamn's part of a line

- `weights`: each patch's particles (`particle_weights`), cells for an MHD level or with load
  balancing `homogeneous`;
- `reach`: the field ghost width;
- `interp` (the interpolation order) and `busy_push` (the particle push timed per patch: a per
  patch mover) beside damn's keys;
- `busy`: hybrid levels' seconds of work, timed in `HybridLevel::per_patch` (so outside the
  exchanges) into `DecompositionLog::busy_of`.

## Costs

The costs (critical path, distance weighted exchanges, migration) are derived from the log in
python (`plamn.amr.read_decomposition`), so their per cell costs can change without a build.
