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
patch work runs on damn's pools) with several ranks and pools, and no scope timing (which makes
the patch work serial); otherwise `whole_patch`.

Where (`inc/plamn/solver/hybrid/advance.hpp`, `move_ions`):

- the push, with `gather_leaving` in flight
- on host memory, each patch's deposits (domain, level ghosts) as one task, with `sum_borders` in
  flight; per patch the same deposits in the same order in either mode

Each patch's time goes into the decomposition log's busy time in both modes.
