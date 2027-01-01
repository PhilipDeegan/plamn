# Tile halos (SoAChunkedWinTS)

SoAChunkedWinTS tiles the particles of a patch, not its fields: each tile is a `SoAChunked` array,
and every tile deposits into the patch's fields ([tiled.md](tiled.md)). A tile's array covers its
own cells and a halo around them.

## The halo

![A tile and its halo](img/tile_halo.svg)

The halo is the particle ghost width (`particleGhostWidth`: 1 at interp 1 with a cell jump of 1, 2
at interp 2 and 3): the neighbours' cells next to the tile, and the patch's ghost layer at the patch
border. `core_(t)` is the tile's own cells, the array's `box()` its cells and its halo. A tile's
array has no cell map margin (`make_tile_particles_` in `tiled.hpp`): a push moves a particle a
cell jump at most, so a crosser stays within the halo, and the rare particle beyond it goes to the
owning tile through the outboxes.

## A crosser through a step

On the host. On the device the sync sends each crosser straight to the tile owning its cell, a
launch over the level's tiles, and no halo is used
([particles_synchronised_mover.md](../../../numerics/particles_synchronised_mover/particles_synchronised_mover.md)).

![A crosser from tile A into tile B's cell through a step](img/tile_halo_step.svg)

1. **Push and sync** (`MultiBorisBackend<SoAChunkedWinTS>::sync_level`): each tile's resettle
   (`resettle_tile`) keeps its crossers in its own chunks, a crosser into a neighbour's cell in its
   halo. Only the particles leaving the patch, level ghosts entering the domain, and particles
   beyond the halo go through the outboxes. One pass, a tile writing only its own array.
2. **Deposit**: each tile deposits its chunks cell by cell, its halo's too. The fields are the
   patch's, so a particle deposits the same whichever tile holds it. A tile's work graph box is its
   whole array, so tiles whose halos reach each other's cells are ordered by the graph
   ([particles_depositor.md](../../../numerics/particles_depositor/particles_depositor.md)).
3. **Settle** (`settle_level`, from `ParticlesSynchronisedMover::settle()`, after the solver's
   deposits, the domain's and the level ghosts'): each tile takes the chunks of the cells it owns from its neighbours' halos
   whole (`expect_from_halos`, `take_from_halos`), then empties its own halo inside the patch
   (`clear_halos`). Three passes, each finished by every tile before the next, as a tile reads its
   neighbours' halos. The next push starts with every halo empty.

The settle is a step of its own, so it runs alongside the moments' border sums, which do not
touch particles (`detail::settle` in `solver/hybrid/advance.hpp`), and the solver waits for it
before computing the moments. With more than one thread a rank it runs on a thread of its own over
the run's tuning's `settle_threads` of the rank's threads (default all but one): that thread and
the graph threads after it (`damn::core::WorkersScope`), the solver keeping the rest.
`settle_threads=0`, or one thread a rank, settles in place. The settle's graph is the push's, bound to it
(`ParticlesSynchronisedMover::settler()`).

## Where the room is

![Tile A's array in memory, its gaps](img/tile_halo_gaps.svg)

A tile's gaps (`TileSetVector::set_slack`, [chunked.md](chunked.md)) are laid out over its own
cells, its edge cells weighted most, and over its halo in the patch (`SlackHalo`): the first layer
weighted as the edges, the second at 0.4 of that, none further. Crossers land in the halo's
first layer, and its second only with a cell jump of 2.

A halo cell holds nothing between settles, so its chunk is empty when a crosser arrives.
`reserve_arrivals` opens an empty chunk at its own slot from the last sort when its arrivals fit
there, so the gap `sort()` laid out after it is its room. A run of empty chunks (a halo's row) keeps
each cell's own room: none takes the room of the cells after it.

Chunked tiles stay sorted through their own changes (resettle, `append_all`, the halo settle), so
`TileSetVector::on_appended` lays out only a tile that is not sorted.

## Level ghosts

The level ghost tiles take the same sync and settle, with gaps only in the ghost layer
(`set_ghost_slack`: a fraction of the layer's particles, most next to the domain). All three level
ghost arrays have them, as the current one is refilled by copies of the old.
