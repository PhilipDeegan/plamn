# Particles synchronised mover

`inc/plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover.hpp` pushes a
level's ion populations, places the pushed particles in their arrays (domain, patch ghosts, level
ghosts) and deposits their moments. Its parts:

| Files | What |
|---|---|
| `particles_synchronised_mover_def.hpp` | `MoverSpec`, `ExecSpec`, `MoveSpec`, `UpdaterMode`, the boxings |
| `movers/` | the movers (below), what they share in `def_movers.hpp` |
| `moving/` | the push of a level's patches per layout (`MultiBoris`): `moving/particles_moving.md` |
| `syncing/` | placing the particles after an in place push (below): `def_syncing.hpp` (the generic way), `chunked_syncing.hpp`, `tiled_syncing.hpp`, `soa_chunked_syncing_mkn.hpp` (on the device) |

## A mover: MoverSpec

```cpp
ParticlesSynchronisedMover<spec, Accessor_t>{accessor}.move_copy(boxings, dt); // predictor
ParticlesSynchronisedMover<spec, Accessor_t>{accessor}.move(boxings, dt);      // corrector
```

`spec` is a `MoverSpec` (`mover_spec<Particles_t>(exec)`): the particles' layout and memory, and an
`ExecSpec`:

| Field | Meaning |
|---|---|
| `backend` | `Any` (the build's: damn's pools on the host), `mkn` (mkn.gpu streams and kernels), `Kokkos` (later) |
| `serial` | a mover on the pools checks they run one task at a time (synchronous, or 1 pool of 1 thread) |

The accessor gives the patches (a level's, `simulator::LevelAccessor`, or one,
`simulator::PatchAccessor`), the boxings each patch's boxing by patch id (`MoverBoxing_t`; one
patch's: `OnePatchBoxings`). A mover keeps no state between calls.

`move_copy` pushes copies and deposits them: the particles stay at time n. `move` pushes in place to
n+1 and places the particles in their arrays; the domain deposit comes after the particle exchange
(`deposit_domain`).

## A mover's steps: MoveSpec

`move_copy` and `move` are `update<copy_spec>` and `update<MoveSpec{}>`; `update<spec>` takes any
`MoveSpec`:

| Field | Meaning |
|---|---|
| `copy` | push copies: the particles stay at time n, the copies are deposited, nothing to sync |
| `deposit` | deposit the pushed particles in the mover |
| `sync` | after an in place push (the particles to n+1), place them with `post_move_sync` |

- The device mover's `move` deposits too.
- The other combinations time the steps on their own (`etc/bench/particles/bench_mover.cpp`).
  Without the sync, the arrays stay as the push left them.

`copy` requires `deposit` and no `sync` (`check_move_spec`).

## Particle fates after a push

After a push, a particle's fate depends only on its cell (`PostMoveSyncCells`):

| Particle | Cell | Fate |
|---|---|---|
| domain | owned (in the domain) | stays |
| domain | the patch ghost layer | patch ghost |
| domain | elsewhere | deleted |
| level ghost | owned | domain |
| level ghost | still in the level ghost layer (no patch of the level covers it) | stays |
| level ghost | another patch's cell | patch ghost |
| level ghost | outside the ghost box | deleted |

A level ghost lives in one patch only (the simulator's `own_level_ghosts_`). One that lands in a
cell another patch of the level covers is handed to that patch as a patch ghost, as a domain
particle would be: no other patch holds a copy of it to keep instead. Kept as a level ghost, it
would come back as a duplicate.

## Synchronisation per layout

- **Generic** (`post_move_sync`): whole array passes: partitions, deletions, moves by box.
- **Chunked layouts, host**: the domain's particles that changed cell go back into their
  chunks' gaps (resettle), level ghosts entering the domain into its gaps, with no sort while
  there is room. The fates are `post_move_sync`'s. An array not sorted yet, or without slack
  (which would mean a sort every push), takes the generic way.
- **SoAChunked, device** (`synced_on_move`): no host access to the particles. One kernel per
  array classifies its slots by cell, appends the movers to their destination array (in no
  particular order) and sets the weight of moved or deleted slots to 0, leaving gaps the
  following sort (`on_moved`) drops.
- **Tiled layouts**: a tile only holds particles whose cell it owns (clamped), and
  `emplace_back` routes by that same owner, so tile `ti` of each array is only ever written
  from tile `ti`. Distinct tiles can be synced concurrently, then `post_move_sync_finalize`
  runs once per patch. For AoSCMTS, only the cells of a tile's ghost layer outside the patch
  domain are visited, through the tile's cellmap; level ghosts only live in patch border tiles.
- **SoAChunkedWinTS** (`moving/detail/soa_chunked_wints_moving.hpp`, the backend's
  `sync_level`): the level's tiles at once, on the push's work graph: each tile's resettle, its
  crossers into a neighbour's cell kept in its halo, then each tile takes the outboxes' particles
  whose cells it owns. Last, per patch, the leavers go into its patch ghosts. The halo's particles
  go to their owners after the deposit: `ParticlesSynchronisedMover::settle()` (a no-op for the
  other layouts; [tile_halos.md](../../data/particles/mutators/tile_halos.md)).
- **SoAChunkedWinTS, device** (unified memory, `mkn_xyz::ParallelParticlesSynchronisedMover`):
  the push is the level's at once (the backend's `move_level`, from `MultiBoris::move` between
  two barriers of its streams): one launch over every tile array of the level (each patch's
  populations' domain and level ghost tiles), a warp a chunk, each array with its patch
  population's fields and coefficients from a table, REF keying each slot, COPY depositing its
  copies. The sync is the level's at once, after every patch's push (the streams meet at a
  barrier, one runs it, the others wait at the next): `detail::LevelSyncOnDevice`
  (`syncing/detail/soa_chunked_wints_syncing_mkn.hpp`), each step a launch over every tile array
  of the level, an array found from a block's index in the table of their ranges. Each particle
  that changed cell goes straight to the tile array owning its new cell (the domain's, the level
  ghosts', the patch ghosts'; `tile_of` on the device), or is dropped: no halo on the device, the
  halo is the host's way of keeping a thread to its own array. The movers are counted per array
  and per chunk (leavers and arrivals), which tells each chunk's room before anything moves
  (its region less what it keeps), so the host reads the counts once: the staging's size, the
  arrays' totals, the arrays to lay out. Then the movers are staged with their destination and
  rank in its chunk, their chunks compacted, room split in each chunk's region, and placed. An
  array short of room, or without the device layout, is laid out again (sorted on the device)
  after the compaction: a wait and a read more, as the flat sync. The deposit is the level's too,
  one launch over every tile array's cells, a warp a cell, each array into its patch's fields
  (`Interpolating::ArraysDeposit`: a dense array's cells reduce-scattered at interp 1, the
  others' a particle an atomic). Nothing to settle: no halo. The steps still slower than they
  need be are `DAMN_SUBOPTIMAL`: logged once, thrown in a release build (damn's
  `doc/core/suboptimal.md`).

Layouts that place every particle themselves after a push (`is_synced_on_move`: the push
records the moves and the layout's own post push step applies them) skip the generic
`post_move_sync` when the spec syncs. The per cell arrays do not: AoSPCTS's push moves particles
between cells but not out to the patch ghosts (`test_multi_updater`'s border moments fail
without the generic step), and AoSPC is untested.

## Deposits

`deposit_domain` resets the moments of a patch and deposits its domain particles, to be
completed by the border sums. As at level initialization, after mode all's push and the
particle exchange, every particle is on the patch owning its cell (`depositDomain` after the
exchange): a particle that left is deposited once, by its new patch.

The device deposit after an in place push (`Interpolating::on_tiles`) runs a block per tile of
`warps` warps (`DepositSpec`), each a contiguous share of the tile's particles: sorted, so each
warp works on its own cells. The default comes from `PLAMN_DEPOSIT_WARPS`, for a bootstrap probe
of the local GPU to set.

## domain_only: patch ghosts entering the domain (to revise)

After the domain_only update, domain particles overlapping the ghost layers of neighbour
patches are sent to those neighbours' patch ghost arrays. After being pushed, some patch ghost
particles may enter the domain: these need to be copied into the domain array, so that they are
transferred to the neighbour patch's ghost array and contribute to the moments there too.

Level ghost particles entering the domain do not need to be copied: they contribute to nodes not
shared with neighbour patches, and level border nodes receive contributions from the old and new
level ghost particles.

## Movers

| Layouts | Mover | Patches |
|---|---|---|
| AoSMapped (`movers/aos_mapped_mover.hpp`) | its own | one after another on the calling thread: the caller threads them (`caller_threads_patches`: `per_patch_threaded`, a patch at a time, timed for the load balancing) |
| tiled (tiled fields) | `ParallelParticlesSynchronisedMover` (`movers/tiled_mover.hpp`) | damn's pools, a task per tile |
| untiled | `FlatParallelParticlesSynchronisedMover` (`movers/flat_mover.hpp`) | damn's pools, a task per patch |
| SoAChunkedWinTS (tiled particles, untiled fields) | `FlatParallelParticlesSynchronisedMover`, backend `soa_chunked_wints_moving.hpp` | one `damn::core::WorkGraph` over the level's tiles, a patch's tiles a group sharing its fields: the push (`point` extent), the copy push with its deposit (the deposit's stencil), the sync, the settle |
| unified memory, tiled or not (SoAChunkedWinTS too) | `mkn_xyz::ParallelParticlesSynchronisedMover` (`movers/tiled_mover_mkn.hpp`) | mkn.gpu's `ThreadedStreamLauncher` (a host thread and stream per patch), device deposit kernels |

The three level movers are behind `ParticlesSynchronisedMover<spec>`'s primary template until they
move to `MoverSpec` themselves.

AoSMapped's `move_copy` pushes copies in batches of 1024 (a thread's buffer, in cache), three passes
each: the first half step (level ghosts out of the ghost box dropped), the fields with the
acceleration and the second half step (those landing in the non level ghost boxes kept), the
deposit. No copy of the arrays and their cell maps untouched; the field reads and the deposit's
writes not interleaved particle by particle (the arrays are not sorted by cell: one particle at a
time costs more in full runs than on a fresh, sorted patch). Its `move` pushes in place, the cell
maps following (`change_icell`), and places the particles as it goes.
