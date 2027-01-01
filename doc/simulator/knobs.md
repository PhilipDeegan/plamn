# Knobs

plamn's own `Simulation` keywords, each written under `simulation/` in the input dict and read
by the simulator (`plamn/knobs.py` lists them):

| Knob | Builder (`plamn/...`) | Modes | Doc |
|---|---|---|---|
| `tiling` | `ph.tiling` (`tiling.py`) | greedy, fit, count | [tiling.md](tiling.md) |
| `clusters` | `ph.clusters` (`clusters.py`) | patch, all, blocks | [clusters.md](clusters.md) |
| `partition` | `ph.partition` (`load_balancing.py`) | levels, keep, finest, aligned | [simulator.md](simulator.md) |
| `decomposition` | `ph.decomposition` (`load_balancing.py`) | (a log: path, every) | [decomposition_log.md](../load_balancer/decomposition_log.md) |
| `decoupling` | `ph.decoupling` (`decoupling.py`) | none, band | [decoupling.md](decoupling.md) |
| `coupling` | `ph.coupling` (`coupling.py`) | the feedback: none, sync, reflux, sync_and_reflux | [coupling.md](coupling.md) |
| `work_mode` | `ph.work_mode` (`work_mode.py`) | [work_mode.md](work_mode.md) | [work_mode.md](work_mode.md) |
| `threading` | `ph.threading` (`threads.py`) | (none: `pools`, `threads_per_pool`, each 1 or above, default 1) | [initialization.md](initialization.md#on-the-thread-pools) |
| `regridding` | `ph.regridding` (`regrid.py`; not `regrid`, pyphare's own keyword) | `mode`: normal, high, auto; `pretag`; `hybrid_denoise`, `mhd_denoise` | [simulator.md](simulator.md#regrid-modes) |
| `tuning` | `ph.tuning` (`tuning.py`) | (none: performance settings, [below](#tuning)) | [knobs.md](#tuning) |

Two plain keywords beside the knobs (`PLAMN_KEYWORDS` in `plamn/__init__.py`), checked when the
dict is written:

| Keyword | Value | Dict |
|---|---|---|
| `time_ratio` | an int, 1 or above: a finer level's steps per coarser step, every level's (none: by the level, `damn::amr::cartesian::time_ratio`: the refinement ratio r for an MHD level without Hall, r squared for hybrid and Hall MHD levels) | `simulation/time_ratio` |
| `init_sync` | a bool (none: true): false keeps each level's own moments until the first synchronization, as PHARE | `simulation/init_sync` |

A knob takes its spec, built and checked by its builder, or a dict of the builder's arguments,
`{"mode": ..., **params}`, made into the same spec and checked the same way (without `mode`, the
builder's default, which is also the default without the knob):

```python
ph.Simulation(..., tiling=ph.tiling(mode="fit", max_tile_size=8))
ph.Simulation(..., tiling={"mode": "fit", "max_tile_size": 8})  # the same
ph.Simulation(..., coupling={"mode": "sync", "pressure": "tensor"})
```

A mode's parameters are its spec's fields only: a parameter of another mode is refused. A spec
writes itself into the dict when called with pyphare's dict populator, `spec(dp)`.

A new knob is a module with a builder and a spec base class, one entry in `KNOBS`: the keyword,
`ph.<knob>` and the dict write follow from it.

## Tuning

`ph.tuning(...)` holds the run's performance settings, written under `simulation/tuning`. They
are process wide (`plamn::core::tuning()`, `inc/plamn/core/tuning.hpp`), and the simulator's
setup sets them before it makes any patch. Each one left out keeps its default:

| Setting | Value | Default |
|---|---|---|
| `over_alloc` | a chunked particle array's gaps, a fraction of its border cells' particles, finite, 0 or above ([chunked.md](../core/data/particles/mutators/chunked.md)) | the layout's: 1 chunked, .05 otherwise |
| `chunk_border` | a chunked domain array's border cells' weight in its gaps, 1 inside; finite, 1 or above | 3 |
| `stream_threads` | host threads for the per patch GPU steps (multi Boris), 1 or above | 1 |
| `gpu_tile_deposit` | a GPU tile deposit's staging forced: `shared_all`, `shared_one` or `global` (throws if it cannot fit: [interpolating.md](../core/numerics/interpolator/interpolating.md)) | `shared_all` if it fits, else `shared_one`, else `global` |
| `gpu_warp_cell_min_ppc` | the particles a shell cell on average from which a GPU deposit uses a warp a cell, 0 or above | 16 |
| `settle_threads` | threads settling the moved particles beside the solver, 0: on the solver's thread ([tile_halos.md](../core/data/particles/mutators/tile_halos.md)) | every worker but one |

```python
ph.Simulation(..., tuning=ph.tuning(gpu_warp_cell_min_ppc=0, stream_threads=2))
```
