# Work modes

How a hybrid level's patch work and the copy after it run: the simulation's `work_mode`
(`inc/plamn/solver/work_mode.hpp`, read into `input::Execution` by `inc/plamn/input/dict/execution.hpp`), from python
`ph.work_mode(...)` (`plamn/work_mode.py`):

```python
ph.Simulation(..., work_mode=ph.work_mode(mode="distance_first_overlaps"))
```

| Mode | |
|---|---|
| `whole_patch` (default) | the patch work on every patch (`HybridLevel::per_patch_threaded`), then the copy |
| `distance_first_overlaps` | the copy in flight while the patch work runs (`damn::mpi::Copy`): the patches feeding other ranks first, a peer's message sent once its patches are done, messages received while the others run, the rest of the copy after. The same values as `whole_patch` |

`HybridLevel::per_patch_then_copy(fn, how, what)` runs them (`inc/plamn/solver/hybrid/level.hpp`),
the copy's leases and accessors from `hierarchy::with_copy` (`inc/plamn/hierarchy/transfers.hpp`).
`distance_first_overlaps` applies to per patch movers (untiled: their leases are no-ops and the
patch work runs on damn's pools) with several ranks and pools, more than one local patch, and no scope timing (which makes
the patch work serial); otherwise `whole_patch`.

Where (`inc/plamn/solver/hybrid/advance.hpp`, `move_ions`):

- the push, with `gather_leaving` in flight
- on host memory, each patch's deposits (domain, level ghosts) as one task, with `sum_borders` in
  flight; per patch the same deposits in the same order in either mode

Each patch's time goes into the decomposition log's busy time in both modes.

## Timeline

`ph.work_mode(mode=..., timeline="dir")` (dict `simulation/work_mode/timeline`), in either mode:
each threaded call of a hybrid level's patch work (`HybridLevel::per_patch_threaded`,
`per_patch_then_copy`) is a line of `dir/rank.<rank>.jsonl` (`inc/plamn/solver/work_timeline.hpp`):
the level, the stage (the call site's name: `push`, `deposit_and_sum`, a computed quantity's
key...), the mode (`work` without a copy), the pools' threads, the times the work began, the
patch work ended and the copy after ended, and per patch its thread, start, end and cells. Each
patch's task writes its own span, as the busy time's; the lines are buffered and written a MiB at
a time. A file that cannot be written stops the recording, said on stderr; the run goes on.

Only threaded calls are recorded: more than one pool, more than one patch on the rank, and no scope
timing (which runs the patches one by one). harris.py writes each invocation's timeline apart,
`<run dir>/timeline/<time>`; `analyse.py` given `<run dir>/timeline` reads the latest:

```sh
python3 etc/bench/harris/harris.py --codes plamn --np 2 --threads 4 --no-timers \
    --work-mode distance_first_overlaps --timeline
python3 etc/experiments/work_timeline/analyse.py <run dir>/timeline
```

`analyse.py` splits the threads' idle time per rank, level, stage and mode: while patches are still
handed out (`dispatch`), after the last one started (`tail`: the threads with nothing left while
the last patches finish), and while the copy after ends (`copy`), with the size of the patches the
tail waits on.

## Steps per cluster

`ph.work_mode(..., clusters=True)` (`work_mode/clusters`): a hybrid level's step a cluster at a
time between its copies (`solver::hybrid::each_cluster`): each part of the step between two
copies (Faraday, Ampere and Ohm, the average, the push, the deposits, the moments) runs on
each of the level's clusters in turn (`HybridLevel::cluster_of`: the patch work, the level
transforms and the depositors and movers on its patches), then the copy on the level. The same
bits as the level at once (`tst/plamn/python/test_cluster_sets.py`). The parts are the step's
stages (`inc/plamn/solver/hybrid/stages.hpp`), which python can run itself:
[step_hooks.md](step_hooks.md).

- The clusters are `Simulation(clusters=)`'s, all or blocks: a cluster's patches are whole sets
  objects ([clusters.md](clusters.md)), else `cluster_of` throws (mode patch: one sets for the
  level).
- No overlap of a push or deposit with its copy (`per_patch_then_copy`): the copy waits for
  every cluster.
- Layouts that settle after their push (SoAChunkedWinTS on the host): each cluster settles at the
  end of its deposit, on its own graph of its tiles, not with the level's border sums.
- Not yet: the polytropic closure (a ghost fill in its pressure), clusters on the device.

## Worker groups

`ph.work_mode(..., groups=(finer, coarse), steal=True, quantum=4, segments=0)`
(`work_mode/groups/...`): the patch work on a damn `Executor` (`inc/damn/core/exec/executor.hpp`)
of two worker groups, the main thread not in either: it drives them (copies, MPI). Group 0 takes
the finer levels' patch work first, group 1 level 0's (coarse 0: none, level 0's in group 0);
with `steal` a group's threads take the other's tasks when they have none. A level's patch work
(`HybridLevel::per_patch_threaded`) is a task a patch, the main thread waiting; in a task, serial.

With clusters coupling `lag` the rest's held back stages are tasks too, in level 0's group, in
segments each ending in a copy on the main thread. A task is a chunk of `quantum` patches, or with
`quantum=0` (the default) of about equal weight (particles and cells), 4 tasks a worker. Its cost
is its seconds in the last lagged step (the chain alike each step until a regrid), at first its
weight: the Executor gives a group's threads the costliest first, other groups' the cheapest.
After each step of the finer level the main thread runs `segments` more (waits for their tasks,
copies, submits the next's); 0 (the default): those due by cost in even shares over the finer
steps, each segment's cost the slowest rank's. Every rank's copies come at the same points, in
the same order.

`chunks=(finer, coarse)`: tasks a worker of the finer levels' patch work and of level 0's
(patches of about equal weight), 0 (the default): a task a patch; level 0's also sets the held
back stages' tasks a worker (0: 4).

`PLAMN_LAG_LOG=1`: rank 0 prints each coarse step of a lagged level (stderr): lockstep or lagged,
its seconds (the slowest rank's), the finer steps and their average, the held back tasks'
summed seconds.
