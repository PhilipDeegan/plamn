# Tiling: `Simulation(tiling=...)`

How every patch's tile sets (tiled fields, tiled particle layouts, a level's sets) are cut into
tiles. damn's modes (damn: `doc/core/data/tiles/tiling.md`), one active:

```python
ph.Simulation(..., tiling=ph.tiling(max_tile_size=8, greedy_axis="y"))  # greedy: slabs
ph.Simulation(..., tiling=ph.tiling(mode="fit", max_tile_size=(10, 5, 10)))
ph.Simulation(..., tiling=ph.tiling(mode="count", counts=(2, 2, 1)))
```

`ph.tiling(mode="greedy", **params)` (`plamn.tiling.tiling`) builds the mode's spec from its
params and checks them there; `Simulation(tiling=...)` takes such a spec, or a dict of the same
arguments made into it ([knobs.md](knobs.md)).

| `ph.tiling(mode=...)`: class (`plamn/tiling.py`) | dict, under `simulation/tiling/` | Tiles along an axis |
|---|---|---|
| greedy: `Greedy(min_tile_size=4, max_tile_size=10, min_patch_size_before_split=2*min, greedy_axis="x,y,z")` | `mode` greedy, `greedy/{min_tile_size, max_tile_size, min_patch_size_before_split, greedy_axis}` | max size tiles wherever possible, the remainder rebalanced; only `greedy_axis`'s axes split |
| fit: `Fit(max_tile_size=10)` | `mode` fit, `fit/max_tile_size` | the fewest tiles under the axis's max |
| count: `Count(counts=1)` | `mode` count, `count/counts` | `counts` tiles (1: not split), the length spread |

- Per axis values: one for every axis, or one per axis; fewer than three repeat the last.
- A spec writes itself into the dict when called with a populator, `spec(dp, path)`: the
  simulation's is written under `simulation/tiling`.
- `input::dict::tiling` (`inc/plamn/input/dict/execution.hpp`) reads it into a
  `damn::core::TilingSpec`, `input::Execution::tiling`: every mode's tree given is held, `mode`
  the active one; an unknown mode throws, and a mode without its tree fails `input::check`. The
  `Simulator` keeps it, and each patch's layout points at it
  (`damn::core::PatchLayout::tiling`): fields (`GridTileSet`), particles (`make_particles(layout)`) and level
  sets (`LevelTileSet`) are tiled from the layout.
- Without `tiling`: damn's `default_tiling()`, greedy with tiles of 4 to 10 cells. Layouts made
  outside a simulator (tests, tools) have no tiling and get it too; a test wanting other tiles
  points its layout's `tiling` at a spec, or passes one to `make_particles` / `LevelTileSet`.
