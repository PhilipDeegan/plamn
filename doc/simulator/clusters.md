# Clusters: `Simulation(clusters=...)`

How a level's patches are grouped into clusters, a cluster's patches worked on together. Today:
a copy's receiving tile sets (SoAChunkedWinTS in unified memory) are received a cluster at a
time (`doc/amr/device_items.md`), and in modes all and blocks a cluster's patches are in sets of
their own ([level_sets.md](../models/level_sets.md)): what works per sets object (zeroing the
moments, a level transform's launch) is per cluster. Step hooks: [step_hooks.md](step_hooks.md).

```python
ph.Simulation(..., clusters=ph.clusters(mode="all"))
ph.Simulation(..., clusters=ph.clusters(mode="blocks", side=2))  # 2^dim patches a cluster
```

`ph.clusters(mode="patch", **params)` (`plamn.clusters.clusters`) builds the mode's spec from
its params and checks them there; `Simulation(clusters=...)` takes such a spec, or a dict of the
same arguments made into it ([knobs.md](knobs.md)).

| `ph.clusters(mode=...)`: class (`plamn/clusters.py`) | dict, under `simulation/clusters/` | A cluster |
|---|---|---|
| patch: `Patch()` | `mode` patch | a patch |
| all: `All()` | `mode` all | every patch of the level |
| blocks: `Blocks(side=2)` | `mode` blocks, `blocks/side` | `side^dim` patches: a patch's lower corner over `side` of its extents |

- `clusters_from(sim)` (`inc/plamn/simulator/clusters.hpp`) reads it into a
  `core::ClustersSpec` (damn's `OneOf`, `inc/plamn/core/data/clusters.hpp`): `mode` the active
  one, a mode without its tree, or an unknown mode, throws. The `Simulator` keeps it, each
  patch's layout points at it (`PatchLayout::clusters`) and its tile sets take it
  (`make_particles(layout)`). `cluster_key(spec, box, i)`: patches with equal keys are one
  cluster.
- `storage_key(spec, box)`: the sets a patch is in, its cluster's in modes all and blocks; in
  mode patch, or without `clusters`, one for the level (sets per patch would multiply the
  allocations and launches). The same run either way (`tst/plamn/python/test_cluster_sets.py`).
- Without `clusters`: a patch each. Tile sets made outside a simulator (tests, tools) have none,
  a set each; a test sets a set's `clusters`.
