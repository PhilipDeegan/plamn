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
- **Per tile, elementwise across centerings:** `Ez += n` at the same index, four ways:
  - a plain loop;
  - mkn.avx `UnSpan` per row (unaligned loads);
  - "peel": per row, scalar until both pointers are aligned, then aligned `AsymmetricSpan`, as mkn.avx `Grid` does;
  - `AsymmetricGrid` over the whole tile, one index for both fields, so only when their strides match.
- **Flat over the slices:** `B *= a`.

Every padding gives the same checksum, and every add way the loop's Ez. Times are in ms: the
fastest of 10, on one core of a Ryzen 9 9955HX3D (AVX-512) in power-saver mode, built with clang
`-O3 -march=native -w mkn.avx`. Tiled means damn's default tiles, at most 10 cells per side. A
`-` under Grid means the strides differ on some tile, so it cannot run.

| Level | Tiles | Padding | Values | curl_x | to_dual | scale | add: loop | UnSpan | peel | Grid |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 x 24^3 (cache) | untiled | packed | +0.0 % | 0.056 | 0.043 | 0.029 | 0.020 | 0.026 | 0.095 | - |
|  |  | starts 64 B | +0.0 % | 0.056 | 0.043 | 0.029 | 0.020 | 0.026 | 0.095 | - |
|  |  | yee | +3.0 % | 0.056 | 0.042 | 0.033 | 0.022 | 0.027 | 0.035 | 0.034 |
|  |  | yee, starts 64 B | +3.0 % | 0.056 | 0.042 | 0.034 | 0.022 | 0.028 | 0.035 | 0.034 |
|  |  | rows 64 B | +12.3 % | 0.057 | 0.042 | 0.037 | 0.024 | 0.026 | 0.028 | 0.026 |
|  |  | yee, rows 64 B | +13.6 % | 0.057 | 0.042 | 0.038 | 0.024 | 0.025 | 0.028 | 0.026 |
|  | tiled (108) | packed | +0.0 % | 0.128 | 0.116 | 0.078 | 0.061 | 0.084 | 0.258 | - |
|  |  | starts 64 B | +0.1 % | 0.128 | 0.116 | 0.078 | 0.061 | 0.086 | 0.250 | - |
|  |  | yee | +6.8 % | 0.130 | 0.115 | 0.087 | 0.062 | 0.086 | 0.165 | 0.168 |
|  |  | yee, starts 64 B | +6.9 % | 0.130 | 0.116 | 0.086 | 0.062 | 0.086 | 0.166 | 0.169 |
|  |  | rows 64 B | +17.3 % | 0.133 | 0.117 | 0.090 | 0.066 | 0.082 | 0.110 | - |
|  |  | yee, rows 64 B | +31.4 % | 0.139 | 0.117 | 0.107 | 0.071 | 0.087 | 0.116 | 0.083 |
| 32 x 64^3 (~500 MB) | untiled | packed | +0.0 % | 5.965 | 3.628 | 7.849 | 3.194 | 3.357 | 9.727 | - |
|  |  | starts 64 B | +0.0 % | 5.955 | 3.601 | 7.845 | 3.190 | 3.351 | 9.748 | - |
|  |  | yee | +1.2 % | 5.977 | 3.594 | 8.088 | 3.195 | 3.414 | 3.464 | 3.748 |
|  |  | yee, starts 64 B | +1.2 % | 6.001 | 3.624 | 7.996 | 3.166 | 3.358 | 3.462 | 3.746 |
|  |  | rows 64 B | +5.1 % | 6.284 | 3.907 | 8.325 | 3.394 | 3.571 | 3.593 | 4.250 |
|  |  | yee, rows 64 B | +5.6 % | 6.537 | 3.920 | 8.355 | 3.403 | 3.583 | 3.582 | 4.265 |
|  | tiled (10976) | packed | +0.0 % | 21.453 | 17.192 | 25.376 | 14.032 | 15.426 | 33.664 | - |
|  |  | starts 64 B | +0.1 % | 20.948 | 16.653 | 25.331 | 12.733 | 14.019 | 33.129 | - |
|  |  | yee | +6.2 % | 21.358 | 16.459 | 27.552 | 12.961 | 14.367 | 20.473 | 20.990 |
|  |  | yee, starts 64 B | +6.3 % | 21.799 | 16.502 | 27.677 | 13.024 | 14.256 | 20.416 | 20.883 |
|  |  | rows 64 B | +13.1 % | 24.081 | 17.910 | 28.937 | 14.460 | 15.268 | 17.219 | - |
|  |  | yee, rows 64 B | +20.2 % | 24.065 | 17.924 | 29.822 | 14.749 | 15.713 | 17.518 | 15.090 |

On the CPU so far:

- **Compiler vectorised loops do not care about the layout.** Neither the stencils nor the
  elementwise add gain from Yee padding or aligned starts. Their unaligned loads cost nothing
  extra (as damn's `alignment.md` found), and the plain loop is the fastest add everywhere.
- **mkn.avx's `UnSpan` (unaligned) does not care either.** It runs 5 to 40 % behind the loop on any
  layout.
- **Aligned lanes need Yee.** Peeling to a common aligned point runs the rows scalar when two
  fields' relative alignment is off: 3 to 5 times the loop's time packed. Yee keeps the relative
  alignment the same on every row and brings peel and `Grid` to 1.1 to 1.7 times the loop's time
  untiled, 1.6 to 2.7 times on 10^3 tiles (short rows: the scalar peel is a large part of each).
  With aligned rows too, `Grid` comes closest: 1.0 to 1.2 times.
- **Rows aligned without Yee** share strides on most tiles but not all: tiled, a dual row whose
  length is already a multiple of 8 keeps its own pitch, so `Grid` cannot run. Yee plus aligned
  rows always shares strides, at +6 to 31 % memory.
- **What each costs is its values.** Flat level operations slow down about in proportion: Yee
  +1 to 7 %, rows aligned +5 to 17 %, both +6 to 31 %.
- **Tiles' own ghosts** cost far more than any padding: tiled, the same level takes about 3.5
  times untiled's time. That is a question for the tiles, not their padding.

So for the CPU: packed by default, with kernels that take each field's strides and load
unaligned (loops, or mkn.avx `UnSpan`). Yee, optionally with aligned rows, is the layout for code
that indexes several centerings with one index (mkn.avx `Grid` as it is), at its memory cost.

Found in mkn.avx on the way: `UnSpan<double>::operator+=` does not compile with an
`UnSpan<double const>` right hand side (it reads `that.span`, protected in another
instantiation).

Still to measure: the GPU (block per tile and flat launches, CUDA and ROCm), multiple threads (the
bandwidth shared), and 2D.
