# Tile padding

How a tile's values sit in its patch's slice of a field (`inc/plamn/models/tile_padding.hpp`).
It is a proof of concept of damn #110's padding strategies, used to settle the API damn should
offer. `LevelTileSet` takes the padding per tile, as a `(patch, tile) -> TilePadding` callable or
one value for every tile. Its default keeps the layout from before: tile starts aligned to
`damn::aligned_bytes`, nothing else.

`TilePadding` is a run time value. Its parts combine, and all off means packed (`NoPadding`):

| Field | Strategy | Effect |
|---|---|---|
| `align` | `AlignedPadding` | the tile's first value on a multiple of this many values |
| `yee` | `YeePadding` | dual directions padded to the primal length, except the outermost: every centering then has the same row and plane pitch |
| `row_align` | rows padded | the innermost pitch rounded up to a multiple of this many values |

`TileShape` gives a tile's `shape` (its values, ghosts included) and its `pitch` (the values
allocated), and `strides()` follows from the pitch. Views and kernels index through the strides,
so a padded tile reads like a packed one.

## Measured

`etc/bench/models/bench_tile_padding.cpp` runs on a 3D level of cubic patches, ghost width 2.

- **Per tile:** the curl `Jx = d_y Bz - d_z By` (three centerings), and `Ez = (n(k) + n(k + 1)) / 2` (a primal moment onto dual rows).
- **Flat over the slices:** `B *= a`.

Every padding gives the same checksum. Times are in ms: the fastest of 10, on one core of a Ryzen 9
9955HX3D in power-saver mode, built with clang `-O3 -march=native`. Tiled means damn's default
tiles, at most 10 cells per side.

| Level | Tiles | Padding | Values | curl_x | to_dual | scale |
|---|---|---|---|---|---|---|
| 4 x 24^3 (cache) | untiled | packed | +0.0 % | 0.056 | 0.044 | 0.029 |
| | | starts 64 B | +0.0 % | 0.056 | 0.044 | 0.029 |
| | | yee | +3.0 % | 0.057 | 0.043 | 0.033 |
| | | yee, starts 64 B | +3.0 % | 0.056 | 0.043 | 0.033 |
| | | rows 64 B | +12.3 % | 0.057 | 0.043 | 0.036 |
| | tiled (108) | packed | +0.0 % | 0.128 | 0.120 | 0.076 |
| | | starts 64 B | +0.1 % | 0.129 | 0.118 | 0.076 |
| | | yee | +6.8 % | 0.130 | 0.119 | 0.086 |
| | | yee, starts 64 B | +6.9 % | 0.131 | 0.121 | 0.086 |
| | | rows 64 B | +17.3 % | 0.133 | 0.120 | 0.089 |
| 32 x 64^3 (~500 MB, past L3) | untiled | packed | +0.0 % | 5.97 | 3.64 | 7.85 |
| | | starts 64 B | +0.0 % | 5.96 | 3.66 | 7.90 |
| | | yee | +1.2 % | 6.04 | 3.64 | 8.07 |
| | | yee, starts 64 B | +1.2 % | 6.01 | 3.62 | 8.06 |
| | | rows 64 B | +5.1 % | 6.27 | 3.92 | 8.32 |
| | tiled (10976) | packed | +0.0 % | 20.8 | 16.9 | 25.4 |
| | | starts 64 B | +0.1 % | 20.8 | 17.0 | 25.3 |
| | | yee | +6.2 % | 21.2 | 16.7 | 27.5 |
| | | yee, starts 64 B | +6.3 % | 21.8 | 16.7 | 27.5 |
| | | rows 64 B | +13.1 % | 23.4 | 18.3 | 28.8 |

On the CPU so far:

- **Yee padding** gains nothing on the mixed centering kernels. The vectorised inner loops load
  unaligned anyway, so keeping the streams' relative alignment row after row does not show. What
  it costs is its values: +1 to 7 % memory, and flat level operations slower by about as much.
- **Aligned tile starts** change nothing on the CPU. The GPU's block per tile kernels are where
  damn's measurements found them to matter (`damn/doc/etc/bench/alignment.md`).
- **Padded rows** are the worst everywhere, as damn found.
- **Tiles' own ghosts** cost far more than any padding: tiled, the same level takes about 3.5
  times untiled's time. That is a question for the tiles, not their padding.

Still to measure: the GPU (block per tile and flat launches, CUDA and ROCm), multiple threads (the
bandwidth shared), and 2D.
