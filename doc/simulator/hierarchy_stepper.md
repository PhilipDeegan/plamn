# Hierarchy stepper

`inc/plamn/simulator/hierarchy_stepper.hpp`: `plamn::HierarchyStepper` steps a hierarchy. It owns
the stepping, the Simulator the levels' work:

| The stepper | The Simulator's ops (`Simulator::StepOps`) |
|---|---|
| the input's `timestepper::Spec`, its mode's functions ([timestepper.md](../timestepper/timestepper.md)) | `bound(ln, cfl)`: level `ln`'s stable dt bound over the ranks (hybrid: whistler, particles; MHD: fast + Hall, diffusive) |
| where the run is in time: `timestepper::Stepping` (`time()`) | `advance(ln, step)`: a level's step by its model |
| the substeps' split over the levels: damn's `TimeRefinement` (`doc/amr/time_refinement.md` in damn), kept across steps | `prepare_step`, `first_step`, `last_step`, `synchronize`, `after_step`: a level's step boundaries ([level_steps.md](../solver/hybrid/level_steps.md)) |
| each level's substep count and dts, recorded around the ops' `first_step` and `advance` | |
| the adaptive run stops: a non-finite wave speed, the substep and shrink limits | |
| what a restart keeps: the clock's state and the split's (`clock_state()`, `split_state()`, `restore()`) | |

- `set(spec)`: the input's, at setup.
- `start(ops)`: a start or a restart from `time().start`, the levels' dts and the split afresh,
  the clock continued when restored and the `Spec` resumes it, the first step's dt (`time().dt`).
- `advance(boxes, ops, split)`: a level 0 step, the split made with `split` (SAMRAI's, `grow_dt`
  1e3) on the first; its dt.
- `finished()`: the `Spec`'s.

The Simulator's `advance()` rebalances, has the stepper advance, then regrids and samples the
decomposition at their intervals.
