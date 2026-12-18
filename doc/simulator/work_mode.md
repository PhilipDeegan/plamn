# Work modes

How a hybrid level's patch work and the copy after it run: the simulation's `work_mode`
(`inc/plamn/solver/work_mode.hpp`, read by `inc/plamn/simulator/work_mode.hpp`), from python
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
