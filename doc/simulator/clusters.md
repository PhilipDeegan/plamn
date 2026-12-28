# Clusters: `Simulation(clusters=...)`

How a level's patches are grouped into clusters, a cluster's patches worked on together. Today:
a copy's receiving tile sets (SoAChunkedWinTS in unified memory) are received a cluster at a
time (`doc/amr/device_items.md`), and in modes all and blocks a cluster's patches are in sets of
their own ([level_sets.md](../models/level_sets.md)): what works per sets object (zeroing the
moments, a level transform's launch) is per cluster. Step hooks: [step_hooks.md](step_hooks.md).

```python
ph.Simulation(..., clusters=ph.clusters(mode="all"))
ph.Simulation(..., clusters=ph.clusters(mode="blocks", cells=64))  # 64^dim cells a cluster
ph.Simulation(..., clusters=ph.clusters(mode="coupling"))  # read by the finer level, the rest
ph.Simulation(..., clusters=ph.clusters(mode="coupling", margin=8))  # 8 cells more in the first
```

`ph.clusters(mode="patch", **params)` (`plamn.clusters.clusters`) builds the mode's spec from
its params and checks them there; `Simulation(clusters=...)` takes such a spec, or a dict of the
same arguments made into it ([knobs.md](knobs.md)).

| `ph.clusters(mode=...)`: class (`plamn/clusters.py`) | dict, under `simulation/clusters/` | A cluster |
|---|---|---|
| patch: `Patch()` | `mode` patch | a patch |
| all: `All()` | `mode` all | every patch of the level |
| blocks: `Blocks(cells=64)` | `mode` blocks, `blocks/cells` | the patches whose lower corners are in one block of `cells^dim` of the level's cells, whatever their extents |
| coupling: `Coupling(margin=None, lag=0, retune=0)` | `mode` coupling, `coupling/margin`, `coupling/lag`, `coupling/retune` | two: the patches the finer level reads (its boxes coarsened, grown by the coupling band: `Simulator::coupled`) and `margin` cells more, first, then the rest; one without a finer level |

Mode coupling splits a level by its finer level, not by a patch's box: the split changes with
the finer level's regrids (a step's clusters are rebuilt on either level's new generation), so
its patches stay in the level's one sets object, as in mode patch. The decoupled cluster is the
coarser step's work the finer level never waits for.

`margin`: how far the decoupled cluster's lag may spoil the first cluster's values while the
first runs on without it (each stage spreads them about a cell further), kept clear of what the
finer level reads. None: a phase (predictor 2 and the corrector, 6 stages) times the cells a
stage reaches, a particle's jump or the interpolation stencil's reach, whichever is more: 6 at
interp 1, cell jump 1. `Simulator::coupled` stays what the finer level reads, without it.

`lag=N` (1 to 9, with `work_mode(clusters=True)`, no step hooks): the step's first 9 - N stages
in step (each cluster's, then the level's copy), its last N the first cluster's alone (copies
between its patches), the rest's held back until the finer level has stepped (before its
synchronize), copying into the rest, the last copy over the level. The first cluster's predicted
and averaged fields start as the em, so its ghosts only the rest fills are stale but finite.

- lag 1: the rest's ohm3 reads only what it would in step: every level as in step, bit equal.
- lag 2: the first cluster's ohm3 reads the rest's corrector B ghosts before the rest makes them:
  once the rest's corrector is copied over the level, the first's patches linked to the rest's
  redo ohm3 (it overwrites E only, its B and moments still there): bit equal too.
- lag 3: the first cluster's deposit2 border sums lack the rest's deposits. Its border patches'
  deposits are kept before its sums; once the rest has deposited, a sum from the rest into the
  first adds the rest's (unsummed yet), then the rest's sum reads the first's kept deposits, the
  first's border redoes the moments, and the corrector and ohm3 go as lag 2: every level as in
  step, but for the order of the border sums' additions (~1e-16).
- lag 4: the rest's push too. The first's deposits keep its leavers (patch ghosts) until the
  rest's late gather; after the rest's push its leavers are gathered into the first, then into
  the rest (the first's with them); the first's border redeposits, the differences from its
  deposits before the sums summed into the first (moments and ohm3 then redone where they reach),
  its redeposited values the rest's sums' sources, then as lag 3: every level as in step but for
  the order of the border sums' additions (~1e-16).
- lag 5 and more: the first cluster's lagged stages read the rest's ghosts before the rest has
  made them, so its values near the rest are wrong, by at most the margin: the finer level reads
  the same as in step a coarse step on, but the rest is not caught up (its values near the first,
  and the first's margin, wrong): a test of the margin, not a run. The default margin is then
  lag's stages.

`retune=N` (0 off, else 2 and above): every N coarse steps one in lockstep and one lagged, each
timed (the slowest rank's), then the faster for the rest; the first after a regrid in lockstep.
Every rank decides alike. With `work_mode` groups the lagged stages run beside the finer level's
([work_mode.md](work_mode.md)).

- `input::dict::clusters` (`inc/plamn/input/dict/execution.hpp`) reads it into a
  `damn::core::ClustersSpec` (damn's doc/core/data/clusters.md),
  `input::Execution::clusters`: `mode` the active one; an unknown mode throws, and a mode without
  its tree fails `input::check`. The `Simulator` keeps it, each
  patch's layout points at it (`damn::core::PatchLayout::clusters`) and its tile sets take it
  (`make_particles(layout)`). `cluster_key(spec, box, i)`: patches with equal keys are one
  cluster.
- `storage_key(spec, box)`: the sets a patch is in, its cluster's in modes all and blocks; in
  modes patch and coupling, or without `clusters`, one for the level (sets per patch would multiply the
  allocations and launches). The same run either way (`tst/plamn/python/test_cluster_sets.py`).
- Without `clusters`: a patch each. Tile sets made outside a simulator (tests, tools) have none,
  a set each; a test sets a set's `clusters`.
