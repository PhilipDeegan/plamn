# Clusters: `Simulation(clusters=...)`

How a level's patches are grouped into clusters, a cluster's patches worked on together. Today:
a copy's receiving tile sets (SoAChunkedWinTS in unified memory) are received a cluster at a
time (`doc/amr/device_items.md`), and in modes all and blocks a cluster's patches are in sets of
their own ([level_sets.md](../models/level_sets.md)): what works per sets object (zeroing the
moments, a level transform's launch) is per cluster. Step hooks: [step_hooks.md](step_hooks.md).

```python
ph.Simulation(..., clusters=ph.clusters(mode="all"))
ph.Simulation(..., clusters=ph.clusters(mode="blocks", side=2))  # 2^dim patches a cluster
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
| blocks: `Blocks(side=2)` | `mode` blocks, `blocks/side` | `side^dim` patches: a patch's lower corner over `side` of its extents |
| coupling: `Coupling(margin=None, ahead=False)` | `mode` coupling, `coupling/margin`, `coupling/ahead` | two: the patches the finer level reads (its boxes coarsened, grown by the coupling band: `Simulator::coupled`) and `margin` cells more, first, then the rest; one without a finer level |

Mode coupling splits a level by its finer level, not by a patch's box: the split changes with
the finer level's regrids (a step's clusters are rebuilt on either level's new generation), so
its patches stay in the level's one sets object, as in mode patch. The decoupled cluster is the
coarser step's work the finer level never waits for.

`margin`: how far the decoupled cluster's lag may spoil the first cluster's values while the
first runs on without it (each stage spreads them about a cell further), kept clear of what the
finer level reads. None: a phase (predictor 2 and the corrector, 6 stages) times the cells a
stage reaches, a particle's jump or the interpolation stencil's reach, whichever is more: 6 at
interp 1, cell jump 1. `Simulator::coupled` stays what the finer level reads, without it.

`ahead=True` (with `work_mode(clusters=True)`, no step hooks): the first cluster's whole step
first, its copies between its own patches only, then the rest's, its copies writing into the rest
only. The first cluster's ghosts only the rest fills keep the step's start values (its predicted
and averaged fields start as the em), so the values near the rest are wrong, by at most the
margin: what the finer level reads is the same as stepping the level at once. The default margin
is then a step's 9 stages. The rest is not caught up yet (its values near the first cluster, and
the first's margin, wrong): a test of the margin, not a run.

- `clusters_from(sim)` (`inc/plamn/simulator/clusters.hpp`) reads it into a
  `core::ClustersSpec` (damn's `OneOf`, `inc/plamn/core/data/clusters.hpp`): `mode` the active
  one, a mode without its tree, or an unknown mode, throws. The `Simulator` keeps it, each
  patch's layout points at it (`PatchLayout::clusters`) and its tile sets take it
  (`make_particles(layout)`). `cluster_key(spec, box, i)`: patches with equal keys are one
  cluster.
- `storage_key(spec, box)`: the sets a patch is in, its cluster's in modes all and blocks; in
  modes patch and coupling, or without `clusters`, one for the level (sets per patch would multiply the
  allocations and launches). The same run either way (`tst/plamn/python/test_cluster_sets.py`).
- Without `clusters`: a patch each. Tile sets made outside a simulator (tests, tools) have none,
  a set each; a test sets a set's `clusters`.
