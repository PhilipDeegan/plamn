# Per cell particles

`inc/plamn/core/data/particles/arrays/particles_pc.hpp` stores particles in one container per
cell (`PerCellVector`, viewed by `PerCellSpan`). Iteration and `size()` go through `cell_size_`,
not each cell container's own `size()`, so every bit of per cell bookkeeping must be kept in step
with the containers (`clear()` resets it as the constructor does).

## Moving particles between cells

A push changes particles' cells in place. `move_check(pt, idx, particle)` only registers the move:
the particle already carries its new cell (set by the caller), `pt` carries the old one, so the
departure is registered against the old cell. Per cell:

| Counter | Meaning |
|---|---|
| `gaps_(c)`, `gap_idx_(c)` | indexes of the particles leaving `c`, and their count |
| `add_into_(c)` | arrivals expected in `c` |
| `left_(c)` | departures handled, and the cursor for arrivals assigned into `c` |

`on_moved()` then applies the registered moves:

1. `sync_moved`: each cell reserved and resized for its arrivals, ahead of the copies. Copies
   transiently exceed the final size, before the removals. The pre-move size is recorded so freshly
   reset views start the copy step from it.
2. `sync_add_new`: the movers assigned into their new cells, into the slots opened by the resize,
   cursored by `left_`. Never emplaced, so the per cell sizes stay stable for the removal pass. A
   mover whose new cell is outside `ghost_box()` (a level ghost leaving) has no destination: the
   removal pass deletes it from its old cell.
3. `sync_rm_left`: the leavers removed from their old cell by swap-pop (the last particle into the
   hole), in descending index order, so the indexes still to remove stay valid.
4. `on_appended()`: recount, gap sizing, views reset. It is also what a raw append (without
   `move_check`) calls.

## In a tile

Tiled (`AoSPCTS`, [tile_set.md](../tile_set.md)), the same counters serve the tile set: a
leaver registers at its old cell (`register_leaver`), its arrival at the new cell of the array it
goes to (`expect_arrival`), that array this one or another tile's. `reserve_arrivals`,
`copy_out(dst_of)` and `remove_registered` are steps 1 to 3 above with the destination array
resolved per leaver.

## Device

`sync()` walks every cell on the host for `CPU`; for `GPU_UNIFIED` it launches one kernel thread
per cell, on the given stream if one is passed. The per cell `sync_add_new` / `sync_rm_left`
overloads are the kernels' entry points, the cell from `damn::kernel::idx()`.
