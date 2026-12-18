# Step hooks: `Simulator.advance_with(hooks)`

A level 0 step as `advance()`, each of the stepper's ops (`Simulator::StepOps`,
[hierarchy_stepper.md](hierarchy_stepper.md)) handed to python first: the order of a step's work
on levels and clusters chosen from python, damn's time refinement still choosing the substeps and
their dts (`src/python3/plamn_step_hooks.hpp`).

```python
class Hooks:
    def advance(self, ln, step, run):  # step: t, dt, coarse_t, coarse_dt, first, last, substep
        run()

sim.cpp_sim.advance_with(Hooks())
```

| Hook, if `hooks` has it | Its op |
|---|---|
| `advance(ln, step, run)` | a step of level `ln` by its model |
| `prepare_step(ln, t, run)` | the level's data at `t` kept (the finer level's time interpolation) |
| `first_step(ln, t, coarse_t, coarse_dt, run)` | before `ln`'s first substep: its new level ghosts from the coarser level |
| `last_step(ln, run)` | after its last substep |
| `synchronize(ln, t, run)` | `ln` onto `ln - 1` |
| `after_step(ln, t, last, run)` | after a step of `ln` to `t` (regrid points) |

- A hook without a method: its op runs as it comes. `run()` does the op; a hook may keep it and
  call it from a later hook of the same step (the work it depends on and the work depending on
  it are the caller's to order). An op never run by the end of level 0's `after_step` hook (the
  step's last, before the stepper moves its time on), a `run()` twice or after its step (a throw
  ending it too), raises. `advance()` or `advance_with()` from a hook raises: one step at a time.
- Hooks running every op as it comes are `advance()`, the same bits, and so are stages run in
  order, a stage's clusters in any order (`tst/plamn/python/test_step_hooks.py`).
- A hybrid level's `advance` hook: `run(stages=fn)` runs its step by its stages
  (`inc/plamn/solver/hybrid/stages.hpp`), `fn(s)` running them: `s.stages` their names in order,
  `s.clusters` the level's clusters (a count: `ph.work_mode(clusters=True)`'s, else 1, the level),
  `s.compute(stage, cluster)` a stage's work on a cluster, `s.exchange(stage)` its copy on the
  level (a stage by its name or index), `s.held` whether its copies are held (below). Lockstep: a
  cluster's stage after the previous stage's copy, a copy after every cluster's stage, each once;
  out of order, again, or a stage left undone at the step's end raises, as does `stages` on an
  MHD level.

```python
class Hooks:
    def advance(self, ln, step, run):
        def stages(s):
            for k in s.stages:
                for c in range(s.clusters):  # any order
                    s.compute(k, c)
                s.exchange(k)

        run(stages=stages)
```

- `sim.cpp_sim.clusters(ln)`: level `ln`'s local patches grouped by `simulation/clusters`
  ([clusters.md](clusters.md)), per cluster its patch indices.

## Exchanges per cluster

`s.held`: the level's copies held over its step's stages (level 0, clusters, host, no settle after
the push: not SoAChunkedWinTS), each stage's on a lane of its own (damn `Copy::release_at_done`:
damn's `doc/mpi/copy.md#released`, `inc/plamn/hierarchy/held_copy.hpp`). Then:

- `s.compute(stage, c)` after cluster `c`'s previous stage and its neighbours' (else raises, nothing
  run): `c`'s patches first written by the previous stage's copy, then the stage's work, then
  `c`'s values taken by the stage's copy for every patch they feed (`c` free to go on).
- `s.exchange(stage)` optional: a stage's copy finishes once every cluster went past it, the
  step's end finishes the rest.
- Clusters run apart as far as their neighbours let them: the same bits as `advance()` over the
  same clusters (each value taken at its source's stage, sums folded in their order, particles in
  their order). Against a level without clusters (one sets object), within rounding: the loops
  over the sets differ, and so may a CPU's or compiler's rounding of them (~1e-16 relative).
- Tiled fields (AoSCMTS): a patch leased while the copy reads it (its stage done) or writes it
  (its next stage), nothing held between.
- `s.coupled[c]`: cluster `c` read by the finer level (a patch of it within the coupling band of
  the finer level's boxes, coarsened: `simulation/AMR/decoupling`'s band, else the model's ghost
  width + 1; `sim.cpp_sim.coupled(ln)` per `clusters(ln)`; without clusters, `s.coupled[0]` the
  level's). A schedule running those first leaves
  the others as far behind as their neighbours let them (`test_coupled_clusters_first`).
- `s.ready(stage, c)`: `s.compute(stage, c)` would neither raise nor wait, other ranks' messages
  polled for. Clusters are per rank (`s.clusters`: the local ones) and wait for their remote
  neighbours' messages: a schedule computing ready clusters only (and polling when none is) never
  blocks a rank, so ranks always let each other go on. Below, with blocks of one patch on 3 and 4
  ranks, clusters get up to 2 stages apart (`tst/plamn/python/test_step_hooks.py`).

```python
def stages(s):  # the lowest cluster that can go on, one stage at a time
    at = [0] * s.clusters
    while min(at, default=len(s.stages)) < len(s.stages):
        for c in range(s.clusters):
            if at[c] < len(s.stages) and s.ready(s.stages[at[c]], c):
                s.compute(s.stages[at[c]], c)
                at[c] += 1
                break
```
