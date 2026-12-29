# Device items of particles

`inc/plamn/amr/device_items.hpp` gives damn's device item hooks (damn's
`doc/amr/device_items.md`) for `SoAChunked` particles and `SoAChunkedWinTS` tile sets in
unified memory (GPU builds). damn moves a copy's leaving particles on the device as columns, locally and between
ranks, the host never touching them.

| Hook | Gives |
|---|---|
| `device_items(src)` | SoAChunked: the chunks' cells (`shell()`), their starts and sizes (`one_block_items`), and the columns weight, delta.., v.. (8 bytes each). SoAChunkedWinTS: the ghost box's cells, each a run per tile array holding it, the tiles' columns as groups |
| `device_items_appended(dst, n)` | `dst`'s staging grown by `n` particles on the device, the new particles' columns and their `iCell` columns |

`iCell` is not one of the columns: a particle's cell is its chunk's, so damn's messages leave it
out and write the destination's from the cell a particle arrives in.

## SoAChunkedWinTS

A domain particle leaving the patch box stays in its tile's halo, so a ghost cell's particles
can be in several tile arrays (up to 2^dim): each is one run of the cell. The tile set keeps
`TileSetDeviceItems` (`core/data/particles/mutators/tiled/device_items.hpp`):

- per ghost box cell its runs (CSR) and per run its tile and its cell in that tile's shell, built
  on the host once (a set's tiles never change), copied over to the device;
- per copy: each tile's chunk starts and sizes and its column addresses (written on the host, a
  few per tile), then one kernel over the runs for their offsets and sizes;
- the arrivals, staged for the whole set. After the copy, damn's `items_appended_together`
  receives the destinations by cluster (the sets' `clusters`, the level's:
  `doc/simulator/clusters.md`; none: a set each), each cluster's sets at once
  (`place_incoming_in_tiles`): per arrival on the device its tile (`tile_of`, the clamp owner)
  and its rank in its chunk; the receiving tiles' room reserved together
  (`mkn::gpu::RegionsReserves`; an unsorted tile, or one short of room, laid out again); the
  arrivals written into their room, then adopted by their chunks. A fixed number of launches and
  two read backs per cluster, whatever its tiles.

## Refine

The same hooks take a refine's local pieces to the device (damn's `DeviceItemBlock`):
`ParticleSplitter` has an overload for unified memory SoAChunked arrays and tile sets
(`inc/plamn/amr/device_split.hpp`). Per piece a thread per parent splits it twice: first
counting its children in the fine cells to fill, then, after a scan and one
`device_items_appended` for them all, writing them at its place. `items_appended` places them as
it places a copy's. Pieces across ranks keep the host split.

## Requirements

- Sources must be sorted (every non empty tile, for SoAChunkedWinTS): their chunks give a
  cell's particles. `device_items` throws otherwise.
- The destinations come out unsorted; damn sorts each one after the copy (`items_appended`).
