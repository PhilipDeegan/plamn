# Appending particles cell by cell

`inc/plamn/core/data/particles/appending/cell_appending.hpp` and `column_appending.hpp` put
particles into a host or device array of any layout, one dispatch per layout family, the
particles themselves from the caller.

## `append_cells<type>(particles, CellParticles{cells, counts, ppc, over_alloc}, emit)`

`counts[i]` particles for each cell of `cells` (`i` its flat C order index, as `Chunks::flat`),
`emit(i, out)` appending cell `i`'s to `out` with `out.emplace_back(weight, iCell, delta, v)`.
Cells are emitted in C order (the last direction fastest), so an array's particle order is the
cells' order.

| Layout | Room | Emitted into |
|---|---|---|
| tiled, not chunked | `core::reserve(particles, cells, ppc, over_alloc)`: per tile | the array (each particle finds its tile) |
| chunked tiles | the tiled array's, then per tile its own cells' chunks (`expect_arrivals`, `reserve_arrivals`) | each tile's array, its own cells |
| SoAChunked | every particle and the arrival room, then each cell's chunk | the array |
| others | every particle and the arrival room (`reserve`, where the array has one) | the array |

The arrival room is `arrival_room(cells, ppc, over_alloc)`: `over_alloc` of `ppc` particles per
border cell. Then `on_appended<type>()`.

`MaxwellianParticleInitializer` loads a patch's host arrays through it: `counts` its populated
cells' `nbrParticlePerCell`, `emit` a cell's draws (`load_maxwellian_cell`). GPU_UNIFIED
SoAChunked arrays draw on the device instead (`load_maxwellian_cells`).

## `append_columns<type>(particles, cells, ParticleColumns{weight, iCell, delta, v}, over_alloc)`

`n` particles as host columns, a row a particle (`iCell` and `delta` `n * dim`, `v` `n * 3`),
all in `cells` (else it throws), in any order. They are grouped by cell (a counting sort, each
cell's in the order given), with `ppc` the mean count per cell rounded up, then:

- GPU_UNIFIED SoAChunked: copied to the device in cell order and appended a particle a lane
  (`chunked::append_on_device`): within a cell, their slots' order is not the order given;
- others: `append_cells`.

The python `particles_from_arrays` of a simulator module (`doc/src/python3/particles.md`) uses it.
