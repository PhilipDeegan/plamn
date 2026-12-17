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
  it are the caller's to order). An op never run by the step's end, a `run()` twice or after its
  step, raises.
- Hooks running every op as it comes are `advance()`, the same bits
  (`tst/plamn/python/test_step_hooks.py`).
- `run(patches=None)`: the whole level. A cluster's patches (`patches`, a list of the level's
  local patch indices) are not supported yet: the level's ops restricted to some of its patches
  are the next step.
- `sim.cpp_sim.clusters(ln)`: level `ln`'s local patches grouped by `simulation/clusters`
  ([clusters.md](clusters.md)), per cluster its patch indices.
