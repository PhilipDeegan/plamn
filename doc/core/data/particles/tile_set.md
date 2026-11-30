# Tiled particles

The `tiled` mutator ([layout.md](layout.md)): a patch's particles split into threading tiles, one
`Particles<without(lm, tiled)>` per tile. One container for every inner layout, replacing
`TileSet*` (`AoSTS`, `SoATS`), `MappedTileSet*` (`AoSCMTS`) and `PCTileSet*` (`AoSPCTS`).

## Tiles and ownership

The tiles split the patch box (`damn::core::GhostClampedTileSet`). Every cell of the ghost box has
exactly one owner tile: its own tile for a domain cell, else the clamp owner, the tile of the
nearest domain cell (`TileSet::tag_cells_`). A particle lives in its cell's owner, level ghosts
included: a ghost cell's particles are in one tile, even where tiles' halos overlap.

A tile is named by its index in the tile set. The pusher's tracker carries the index of the tile
holding the particle (`TiledParticleTracker::tile`), not today's `tile_cell` (the local cell of
the tile's lower corner, used to index ndarrays over the whole ghost box where only the corners
were ever read). `tile_of(cell)` is the owner's index, which each tile holds (`idx()`): the cell
to tile map gives the tile, the tile its index.

## Storage: the vector is a span

As for fields (`grid_tiles.hpp`, `field_tiles.hpp`): the owning types derive from their views,
so an owner decays to its view by reference or by a slicing copy, and no second set of view tiles
is kept.

| | Fields | Tiled particles |
|---|---|---|
| tile | `GridTile` : `FieldTile` (+ its `NdArray`) | vector tile : span tile (+ its particle storage) |
| tile set | `GridTileSet` : `FieldTileSet` | tiled vector : tiled span |
| view over the tiles | `TileSetView<Tile_vt, ViewSpan<Tile_vt, Tile_t>>` | the same, over the vector tiles |

- The span tile holds the inner array's span; the vector tile adds the storage and re-points its
  base at it (`GridTile::reset()`), in its copy constructor and at the sync points below.
- The tiled span is the counters' views, the tile set view (`ViewSpan` strides by the vector
  tile's size and yields the span base) and the boxes. The tiled vector adds the owned tile set
  and the counters' storage, and points its base at them once (`View::setBuffer(this)`): the
  counters' shapes never change, only each tile's arrays.
- Kernels capture the base by value (`TileSet_vt view = vec;`): plain data.

This replaces `particles_views_` (a second `GhostClampedTileSet` of span tiles, its own links),
`gap_views_`, the `resolve` / `resolve_gaps` branches in the span constructors, and most
`reset_views()` calls: what is left is each tile re-pointing its base in `reserve` (step 1 below)
and `on_appended`.

The arrays inside the tiles reallocate, but the views are only used in the device phases: the
push registering the moves, then the copies and removals, after `reserve` already re-pointed them.
Between those phases the vectors are used directly, so a resize elsewhere needs no re-point.

## Moves

A push changes particles' cells in place, then `move_check(pt, idx, particle)` registers the move:
`particle` already holds its new cell, `pt` the old cell and the tile. Nothing is copied or
removed until `on_moved()`.

`move_check` is resolved from the outermost mutator inwards. The tiled level decides whether the
particle leaves its tile:

| Particle | New cell | Tiled level |
|---|---|---|
| `Domain` | in the patch box, another tile's | crossing |
| `Domain` | in the patch box, same tile | delegated to the inner array |
| `Domain` | outside the patch box | delegated (stays in its tile's ghost layer; the patch sync takes it) |
| `LevelGhost` | in the ghost box, another owner | crossing (also into another tile's domain cell) |
| `LevelGhost` | in the ghost box, same owner | delegated |
| `LevelGhost` | outside the ghost box | leaver without destination: deleted |

A crossing calls two hooks of the inner arrays, atomically (pushes run tile per thread or block
per tile):

- `register_leaver(pt, idx)` on the source array: the particle is removed by `remove_registered`;
- `expect_arrival(new_cell)` on the destination array (`tile_of(new_cell)`): capacity for it is
  reserved before the copies.

A delegated move is the inner array's own `move_check`, the untiled behaviour: nothing for a flat
array, a cell change for `per_cell` / `mapped` / `chunked`. For `per_cell` that is
`register_leaver` on its old cell and `expect_arrival` on its new one, the same two hooks with the
same array on both sides.

### Counters by index space

The counters belong to the innermost array, indexed by its own index space, not to the tiled
level:

| Inner array | Index space | Counters |
|---|---|---|
| flat AoS / SoA | one | a scalar each |
| `per_cell` | cells of its ghost box | one per cell, as `PerCellVector` today |
| `mapped` | one (its cell map is not a counter) | a scalar each |
| `chunked` | cells (chunks) | per chunk |

`ParticleTranslationTracker` becomes these counters parameterised by the index space: `gaps`,
`gap_idx` (leavers registered), `add_into` (arrivals expected), `left` (leavers handled, and the
copy cursor), `cap`. The tiled level keeps only the tile set and the cell to tile map. Today's
tile set wide ndarrays (`TileSetVector` / `PCTileSetVector` sized over every ghost box cell) go.

This also gives `per_cell` one leaver list per cell for both within-tile and cross-tile leavers:
`PCTileSet`'s merged removal pass (two lists, one pass) needs no merging any more.

## Applying the moves: `on_moved()`

1. **reserve**: each innermost array grows by its `add_into` (reserve and resize), the views keep
   the pre-move sizes, so the copies append from there. Copies transiently exceed the final size
   until the removals.
2. **copy_out**: each array copies its registered leavers into their destination, the array
   owning the particle's new cell: `dst_of(new_cell)` given by the container, the same array for
   a within-tile move. Leavers without destination (outside the ghost box) only count as left.
   The slot in the destination comes from a compare and swap on its size (push, below).
3. **remove_registered**: each array removes its leavers, once per innermost array: sort the list,
   descending swap-pop (the last particle into the hole), so the indexes still to remove stay
   valid.
4. **on_appended**: recount, views reset. Also what a raw append calls.

The gap vectors are grown to their arrays' sizes when the views are re-pointed before a push
(`reset_views`), not in `on_appended`: refinement appends to the fine level without calling it.

Every array's copies must land before any array removes its leavers (a swap-pop can move a just
appended particle). CPU: two loops over the tiles. GPU: two launches on the stream;
`__syncthreads` would only order one block.

### Per inner array

| | `register_leaver` | `copy_out` | `remove_registered` |
|---|---|---|---|
| flat AoS / SoA | gaps | `assign` into the claimed slot | swap-pop |
| `per_cell` | the old cell's gaps | per cell, today's `sync_add_new` with `dst_of` | per cell swap-pop |
| `mapped` | unmap, gaps | `assign`, map the new index in the destination | swap-pop, `updateIndex` of the moved last particle |
| `chunked` | the chunk's gaps | `insert` into the destination chunk (else the next sort) | leavers become gap fillers (weight 0), no swap-pop |

`mapped`'s within-tile moves stay as now: the map updated in `move_check`, no copy.

## Push, not pull

`MappedTileSet` pulls: each tile scans its neighbours' leaver lists for the particles it owns, so
each tile is the only writer of its vector and cell map. It is host only, and scans every
neighbour's every leaver.

`TileSet` / `PCTileSet` push: the source copies each leaver into its destination, claiming the
slot by a compare and swap on the destination's size. Writers to one destination are concurrent,
but the slots are disjoint and the capacity was reserved in step 1.

The container pushes, for every inner array. `mapped`'s map insert at the destination is the one
shared structure: the CPU sync runs the tiles serially (as `TileSetSpan::sync` does now), and
`mapped` is CPU only. A threaded CPU sync would map the arrivals in a pass of their own, per
destination tile, after the copies.

On the GPU, a block per tile, the block's threads striding its leavers (`TileSetBlockDAO`'s
pattern), instead of today's thread per tile in `TileSetSpan::sync`; the swap-pop stays on one
thread of the block (descending order is sequential).

## Not changing

- `Domain` particles leaving the patch box: not tile crossings, the patch level sync handles them.
- Copy / move constructors and assignment: the views are rebuilt (`on_appended()`, destroy and
  reconstruct in place).
- No top level `begin()` / `end()`: iterate with `enumerate()` / `per_particle()`.

## Open

- Flat arrays under a container need the scalar counters; untiled flat arrays do not (they sort /
  partition): a wrapper owning them, or the counters in the array, unused when untiled.
