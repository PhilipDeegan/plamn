# Particle layouts

`inc/plamn/core/data/particles/particles_layout.hpp`

A layout is a **storage** (how one array holds its particles) plus **mutators** on top of it.
`LayoutMode` names the combinations in use: python, the module names and the tests select by it,
and `parts_of(LayoutMode)` gives its storage and mutators.

## Storage

| Storage | One array is |
|---|---|
| `AoS` | an array of `Particle` |
| `SoA` | a column per component: weight, iCell[dim], delta[dim], v[3] |

## Mutators

Nested in a fixed order, outermost first:

| Mutator | Kind | What it adds |
|---|---|---|
| `tiled` | container | an array per tile |
| `per_cell` | container | an array per cell |
| `mapped` | index | a cell map beside the array |
| `chunked` | index | the array sorted by cell, per cell chunks with gaps between them |

`mapped` and `chunked` both index one array, so a layout has at most one of them. A container
holds `Particles` of the layout without it: `without(AoSPCTS, tiled)` is `AoSPC`.

## Presets

| LayoutMode | Storage | Mutators |
|---|---|---|
| `AoS` | AoS | |
| `AoSMapped` | AoS | mapped |
| `AoS4SoAChunked` | AoS | chunked (pushed staged as SoA blocks: the pusher's choice) |
| `AoSPC` | AoS | per_cell |
| `AoSTS` | AoS | tiled |
| `AoSCMTS` | AoS | tiled, mapped |
| `AoSPCTS` | AoS | tiled, per_cell |
| `SoA` | SoA | |
| `SoAChunked` | SoA | chunked |
| `SoATS` | SoA | tiled |
| `SoAChunkedWinTS` | SoA | tiled, chunked (untiled fields: the tiles are windows) |

`layout_of(parts)` is the inverse; a combination without a preset fails to compile.

## Fields

A preset also says whether the fields are tiled with the particles (`tiles_fields(lm)`): the
tiled presets above tile their fields, each tile its own fields with overlapping ghosts
(`GridTileSet`), except `SoAChunkedWinTS`: its tiles are windows on the patch's fields, so no
sync between tiles' field ghosts is needed. Field types and storage (`UsingResolver`, `PatchStorage`) and the level kernels / host
loops choice follow `tiles_fields`, the particle containers and movers `is_tiled`.

## Resolution

`detail::resolve` (particles_detail.hpp) takes the outermost mutator: a container wraps
`Particles<without(lm, mutator)>`, anything else is one array chosen by its storage and index
mutator. `tiled` is `TileSet*` over any inner array ([mutators/tiled.md](mutators/tiled.md)), `per_cell`
is `PerCell*` ([mutators/per_cell.md](mutators/per_cell.md)); the counters belong to the
innermost array, indexed by its own index space.
