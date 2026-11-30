# Tiled particles

`inc/plamn/core/data/particles/mutators/tiled.hpp`: the API; its definitions in `tiled/on_host.hpp`
(host, and the `DAMN_ALL` ones the device calls too) and `tiled/on_device.hpp` (`GPU_UNIFIED`
only: the block per tile operations).

The `tiled` mutator ([layout.md](../layout.md)): a patch's particles split into threading tiles, one
`Particles<without(lm, tiled)>` per tile. One container (`TileSetSpan` / `TileSetVector`, wrapped
by `TileSetParticles`) for every inner array: flat (`AoSTS`, `SoATS`), mapped (`AoSCMTS`) and per
cell (`AoSPCTS`).

## Tiles and ownership

The tiles split the patch box (`damn::core::GhostClampedTileSet`). Every cell of the ghost box has
exactly one owner tile: its own tile for a domain cell, else the clamp owner, the tile of the
nearest domain cell (`TileSet::tag_cells_`). A particle lives in its cell's owner, level ghosts
included: a ghost cell's particles are in one tile, even where tiles' halos overlap.

A tile is named by its index in the tile set, which each tile holds (`idx()`). The pusher's
tracker carries the index of the tile holding the particle (`TiledParticleTracker::tile`);
`tile_of(cell)` is the index of a cell's owner.

## Storage: the vector is a span

As for fields (`grid_tiles.hpp`, `field_tiles.hpp`): the owning types derive from their views,
so an owner decays to its view by reference or by a slicing copy, and no second set of view tiles
is kept.

| | Fields | Tiled particles |
|---|---|---|
| tile | `GridTile` : `FieldTile` (+ its `NdArray`) | `ParticlesTileVector` : `ParticlesTileSpan` (+ its particles) |
| tile set | `GridTileSet` : `FieldTileSet` | `TileSetVector` : `TileSetSpan` |
| view over the tiles | `TileSetView<Tile_vt, ViewSpan<Tile_vt, Tile_t>>` | the same, over the vector tiles |

- The span tile holds the inner array's span; the vector tile adds the storage and re-points its
  base at it (`reset()`), in its copy constructor and at the sync points below.
- The tiled span is the counters' views, the tile set view (`ViewSpan` strides by the vector
  tile's size and yields the span base) and the boxes. Kernels capture it by value
  (`TileSetSpan view = vec;`): plain data.

The arrays inside the tiles reallocate, but the views are only used in the device phases: the
push registering the moves, then the copies and removals. `reset_views()` re-points them before a
push, `reserve_arrivals()` before the copies, `on_appended()` after. Between those phases the
vectors are used directly, so a resize elsewhere needs no re-point.

## Moves

A push changes particles' cells in place, then `move_check(pt, idx, particle)` registers the move:
`particle` already holds its new cell, `pt` the old cell and the tile. Nothing is copied or
removed until `on_moved()`.

Where a moved particle goes (`dst_tile`):

| Particle | New cell | Destination |
|---|---|---|
| `Domain` | in the patch box | the cell's tile |
| `Domain` | outside the patch box | its own tile (its ghost layer; the patch level sync takes it) |
| `LevelGhost` | in the ghost box | the cell's owner, also into another tile's domain cell |
| `LevelGhost` | outside the ghost box | none |

Registration (atomic: pushes run a tile per thread, or a block per tile or per cell):

| Inner array | Leaver | Arrival | Within its tile |
|---|---|---|---|
| flat | the tile's gaps | the destination tile's count | nothing |
| `per_cell` | `register_leaver`: its old cell's gaps | `expect_arrival`: the destination array's new cell | the same two hooks, same array |
| `mapped` | unmapped, the tile's gaps | | moved in the tile's cell map |

The counters belong to the innermost index space: a flat or mapped tile has one of each (stored by
the container, indexed by tile), a per cell array its own per cell (`ParticleTranslationTracker`).
So a per cell array has one leaver list per cell for within-tile and cross-tile leavers alike, and
one removal pass.

Flat: a level ghost leaving the ghost box is not registered; it stays, `post_move_sync` deletes
it. Mapped and per cell: it is a leaver without destination, removed by the sync.

## Applying the moves: `on_moved()`

1. **reserve_arrivals**: each innermost array grows by its arrivals (reserve and resize), its
   views keep the pre-move sizes, so the copies append from there. Copies transiently exceed the
   final size until the removals.
2. **copy**: each tile copies its registered leavers into their destination array, claiming the
   slot by a compare and swap on its size (writers to one destination are concurrent, the slots
   disjoint, the capacity reserved in 1). Per cell: `copy_out(dst_of)`, the destination resolved
   per leaver (its own array for a within-tile move).
3. **remove**: each innermost array removes its leavers, once: sorted, descending swap-pop (the
   last particle into the hole), so the indexes still to remove stay valid. Per cell:
   `remove_registered()`.
4. **on_appended**: recount, views reset. Also what a raw append calls.

Every array's copies must land before any array removes its leavers (a swap-pop can move a just
appended particle). CPU: two loops over the tiles. GPU: two launches on the stream, a thread per
tile; `__syncthreads` would only order one block.

The gap vectors are grown to their arrays' sizes when the views are re-pointed before a push
(`reset_views`), not in `on_appended`: refinement appends to the fine level without calling it.

### Mapped tiles

Host only (`AoSCMTS` is the CPU layout): the cell maps are updated on the vector, so `move_check`
and `on_moved` are the vector's own overloads. `on_moved` emplaces each leaver into the tile
owning its new cell (mapped there), then swap-pops the leavers, the moved last particle remapped
(`updateIndex`). `on_appended` does not remap: a map follows its `emplace_back`s.

## Not yet

- `chunked` inner arrays (SoA + tiled + chunked): leavers become gap fillers (weight 0), arrivals
  `insert`ed into their chunk, else the next sort.
- GPU copies a block per tile, the block's threads striding the leavers (`TileSetBlockDAO`'s
  pattern), instead of a thread per tile.
