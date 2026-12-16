# Hierarchy stepper

`inc/plamn/simulator/hierarchy_stepper.hpp`: `plamn::HierarchyStepper` steps a hierarchy. It owns
the stepping, the Simulator the levels' work:

| The stepper | The Simulator's ops (`Simulator::StepOps`) |
|---|---|
| level 0's dt: the `Timestepper` ([timestepper.md](timestepper.md)) | `bound(ln, cfl)`: level `ln`'s stable dt bound over the ranks (hybrid: whistler, particles; MHD: fast + Hall, diffusive) |
| the substeps' split over the levels: damn's `TimeRefinement` (`doc/amr/time_refinement.md` in damn), kept across steps | `advance(ln, step)`: a level's step by its model |
| each level's dt: constant, the input's dt over `time_ratio` per level; adaptive, level 0 its step's, a finer level its stable dt, at most its coarser level's step | `prepare_step`, `first_step`, `last_step`, `synchronize`, `after_step`: a level's step boundaries ([level_steps.md](../solver/hybrid/level_steps.md)) |
| the adaptive run stops: a non-finite wave speed, the substep and shrink limits | |
| each level's substep dts in the last advance (`Simulator::substep_dts`) | |
| what a restart keeps: the timestepper's state and the split's (`state()`, `restore()`) | |

- `start(t, ops)`: a start or a restart, the levels' dts and the split afresh, the timestepper
  resumed when restored (same mode and dt); the first step's dt.
- `advance(boxes, ops, t, split)`: a coarse step from `t`, the split made with `split` (SAMRAI's,
  `grow_dt` 1e3) on the first; its dt and the time after it.

The Simulator's `advance()` rebalances, has the stepper advance, then regrids and samples the
decomposition at their intervals.
