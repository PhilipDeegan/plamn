# Tile padding

How a tile's values sit in its patch's slice of a field: damn's
`damn/core/data/tiles/tile_padding.hpp` (damn's doc/core/data/tiles/tile_padding.md), damn #110's
padding strategies. This page has plamn's use of them and their measurements. `LevelTileSet` takes the padding per tile, as a `(patch, tile) -> TilePadding` callable or
one value for every tile. Its default keeps the layout from before: tile starts aligned to
`damn::aligned_bytes`, nothing else.

`TilePadding` is a run time value. Its parts combine, and all off means packed (`NoPadding`):

| Field | Strategy | Effect |
|---|---|---|
| `align` | `AlignedPadding` | the tile's first value on a multiple of this many values |
| `yee` | `YeePadding` | dual directions padded to the primal length, except the outermost: every centering then has the same row and plane pitch |

Rows padded to a multiple of the lane width were measured too (the rows 64 B cases below), lost
everywhere and have no use for correctness, so they are not an option.

`TileShape` gives a tile's `shape` (its values, ghosts included) and its `pitch` (the values
allocated), and `strides()` follows from the pitch. Views and kernels index through the strides,
so a padded tile reads like a packed one.

## Measured

`etc/bench/models/bench_tile_padding.cpp` runs on a 3D level of cubic patches, ghost width 2.

- **Per tile:** the curl `Jx = d_y Bz - d_z By` (three centerings), and `Ez = (n(k) + n(k + 1)) / 2` (a primal moment onto dual rows).
- **Per tile, elementwise across centerings:** `Ez += n` at the same index, five ways:
  - a plain loop;
  - mkn.avx `UnSpan` per row (unaligned loads);
  - "peel": per row, scalar until both pointers are aligned, then aligned `AsymmetricSpan`, as mkn.avx `Grid` does;
  - mkn.avx `AsymmetricGrid` (aligned spans after the peel) and `UnGrid` (unaligned) over the tile: each field's own pitches, the region Ez's values (`Grid::slice`, mkn/mkn.avx#26).
- **Flat over the slices:** `B *= a`.

Every padding gives the same checksum, and every add way the loop's Ez on every layout. Times are in ms: the
fastest of 10, on one core of a Ryzen 9 9955HX3D (AVX-512) in power-saver mode, built with clang
`-O3 -march=native -w mkn.avx`. Tiled means damn's default tiles, at most 10 cells per side.

| Level | Tiles | Padding | Values | curl_x | to_dual | scale | add: loop | UnSpan | peel | AsymmetricGrid | UnGrid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 x 24^3 (cache) | untiled | packed | +0.0 % | 0.057 | 0.042 | 0.029 | 0.020 | 0.025 | 0.095 | 0.133 | 0.024 |
|  |  | starts 64 B | +0.0 % | 0.056 | 0.042 | 0.032 | 0.021 | 0.027 | 0.095 | 0.133 | 0.025 |
|  |  | yee | +3.0 % | 0.056 | 0.042 | 0.034 | 0.022 | 0.028 | 0.036 | 0.050 | 0.026 |
|  |  | yee, starts 64 B | +3.0 % | 0.056 | 0.042 | 0.034 | 0.022 | 0.028 | 0.035 | 0.049 | 0.025 |
|  |  | rows 64 B | +12.3 % | 0.057 | 0.042 | 0.037 | 0.024 | 0.026 | 0.028 | 0.039 | 0.025 |
|  |  | yee, rows 64 B | +13.6 % | 0.057 | 0.042 | 0.038 | 0.024 | 0.026 | 0.028 | 0.040 | 0.025 |
|  | tiled (108) | packed | +0.0 % | 0.128 | 0.115 | 0.079 | 0.060 | 0.084 | 0.256 | 0.327 | 0.070 |
|  |  | starts 64 B | +0.1 % | 0.128 | 0.115 | 0.078 | 0.059 | 0.085 | 0.252 | 0.322 | 0.070 |
|  |  | yee | +6.8 % | 0.129 | 0.115 | 0.088 | 0.063 | 0.088 | 0.183 | 0.244 | 0.073 |
|  |  | yee, starts 64 B | +6.9 % | 0.128 | 0.115 | 0.087 | 0.064 | 0.087 | 0.176 | 0.244 | 0.073 |
|  |  | rows 64 B | +17.3 % | 0.131 | 0.115 | 0.091 | 0.068 | 0.084 | 0.126 | 0.178 | 0.070 |
|  |  | yee, rows 64 B | +31.4 % | 0.139 | 0.116 | 0.108 | 0.072 | 0.089 | 0.131 | 0.183 | 0.074 |
| 32 x 64^3 (~500 MB) | untiled | packed | +0.0 % | 5.978 | 3.644 | 7.922 | 3.163 | 3.315 | 9.891 | 13.181 | 3.084 |
|  |  | starts 64 B | +0.0 % | 5.968 | 3.688 | 7.894 | 3.178 | 3.347 | 10.960 | 13.267 | 3.115 |
|  |  | yee | +1.2 % | 6.035 | 3.654 | 8.115 | 3.144 | 3.384 | 3.458 | 3.900 | 3.097 |
|  |  | yee, starts 64 B | +1.2 % | 6.034 | 3.706 | 8.080 | 3.158 | 3.376 | 3.452 | 3.880 | 3.120 |
|  |  | rows 64 B | +5.1 % | 6.237 | 3.939 | 8.326 | 3.387 | 3.545 | 3.588 | 4.016 | 3.323 |
|  |  | yee, rows 64 B | +5.6 % | 6.542 | 3.945 | 8.344 | 3.364 | 3.525 | 3.549 | 4.001 | 3.300 |
|  | tiled (10976) | packed | +0.0 % | 21.369 | 17.195 | 25.458 | 13.904 | 15.426 | 35.201 | 41.057 | 14.230 |
|  |  | starts 64 B | +0.1 % | 20.878 | 16.570 | 25.387 | 12.637 | 13.986 | 32.767 | 42.030 | 12.956 |
|  |  | yee | +6.2 % | 21.359 | 16.353 | 27.515 | 12.864 | 14.321 | 22.412 | 29.478 | 13.200 |
|  |  | yee, starts 64 B | +6.3 % | 21.816 | 16.472 | 27.558 | 12.979 | 14.334 | 22.318 | 29.373 | 13.275 |
|  |  | rows 64 B | +13.1 % | 24.198 | 17.312 | 28.810 | 14.359 | 15.184 | 18.410 | 24.077 | 14.684 |
|  |  | yee, rows 64 B | +20.2 % | 24.224 | 17.454 | 29.957 | 14.626 | 15.397 | 18.477 | 24.161 | 16.121 |

On the CPU so far:

- **Unaligned loads over each field's own strides are the fastest, on packed tiles.** The plain
  loop and mkn.avx `UnGrid` are equal (`UnGrid` 3.08 ms against the loop's 3.16 untiled from
  memory, 14.2 against 13.9 tiled), and neither gains from any padding. Their unaligned loads
  cost nothing extra, as damn's `alignment.md` found.
- **`UnSpan` per row** runs 5 to 40 % behind them, on any layout.
- **Aligned lanes need Yee, and still lose.** Peeling to a common aligned point runs rows scalar
  when two fields' relative alignment is off: 2.5 to 4.8 times the loop packed. Yee keeps the
  relative alignment the same on every row, bringing the peel to 1.1 to 2.9 times the loop.
  `AsymmetricGrid` is slower still: 1.2 to 3.9 times the loop with Yee, up to 6.6 times packed.
- **Rows aligned without Yee** share strides on most tiles but not all. Tiled, a dual row whose
  length is already a multiple of 8 keeps its own pitch.
- **What each padding costs is its values.** Flat level operations slow down about in
  proportion: Yee +1 to 7 %, rows aligned +5 to 17 %, both +6 to 31 %.
- **Tiles' own ghosts** cost far more than any padding: tiled, the same level takes about 3.5
  times untiled's time. That is a question for the tiles, not their padding.

So for the CPU: packed by default, with kernels that take each field's strides and load
unaligned: loops, or mkn.avx `UnGrid` / `UnSpan`. Yee and aligned starts stay options (for code
that indexes several centerings with one index, or a device where alignment pays), at their
memory cost.

mkn.avx changes this needed: `UnSpan` with a const right hand side (mkn/mkn.avx#25), and in
mkn/mkn.avx#26 every `UnSpan` op unaligned, `Grid` over operands of different shapes and
alignments (before, one index from the left operand's shape, and a peel that could leave values
unset), `Grid::slice` and `UnGrid`.

Still to measure: the GPU (block per tile and flat launches, CUDA and ROCm), multiple threads (the
bandwidth shared), and 2D.
