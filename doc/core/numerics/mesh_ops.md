# Mesh operations: stencils, specs, sinks

Particle <-> mesh operations know nothing about physical quantities. A particle has a stencil
(per direction a start index and weights, per centering); a gather reads fields at their
centerings through it, a scatter writes values through it. What is gathered or deposited, at
which centering and with which values, is a constexpr spec written by the caller (the hybrid
solver's time loop, its outputs, the pusher). Per layout code only traverses particles.

## Stencil

`mesh::Stencil<dim, order>`: per centering (primal, dual) the start index and the `order + 1`
weights per direction, and the primal weights averaged to the dual nodes (`order + 2` from the
primal start - 1, `mesh::Weighing::averaged`); `mesh::set<spec.centerings()>(stencil, to_local,
particle)` sets only the centerings the spec uses. The position comes from
`delta` alone (`delta + (shift - offset)`, `shift - offset` exact), so a particle's weights do not
depend on where its patch or tile starts. The origin is a parameter: a layout (`to_local`), a box
(a tile's ghost box), or a cell's nodes (a warp's or AVX lanes' per cell sums).

## Specs

A deposit spec is a list of entries, one per field:

| member      | what                                                      |
|-------------|-----------------------------------------------------------|
| centering   | per direction primal or dual (a read: or averaged)        |
| scale(p, c) | the value multiplied by the stencil weights               |
| factor(p)   | optional, multiplied after the weights                    |

The value written at a node is `((scale * Wx) * Wy) * Wz`, then `* factor` when there is one.
Entries with the same centering and the same scale share one walk of the stencil (the density
and the flux components on its nodes). A gather spec is a list of `read<centering>()` entries;
the fields go to `mesh::gather` in the spec's order (to `mesh::scatter` too), each summed as
`sum_x(sum_y(sum_z f Wz) Wy) Wx`. Gather and scatter of one centering walk the same stencil: they
are transposes of each other by construction.

The time loop's deposit (density and flux on the moment nodes) and the momentum tensor
(`scale = (vi vj w) mass`, six entries) are specs; the gather of E and B at the particle is one
too, E's dual directions averaged (the transpose of averaging the flux to E's nodes:
[ohm_energy.md](ohm_energy.md)).

## Sinks

A scatter writes through a sink. Only the field sink exists so far; the others are the next
step:

| sink                     | where                                         | traversal                      |
| ------------------------ | --------------------------------------------- | ------------------------------ |
| field                    | the field, plain or atomic (`Operators`)      | any                            |
| tile stage (planned)     | a tile's footprint in shared memory, flushed  | block per tile (GPU)           |
| warp registers (planned) | a cell's footprint, reduce-scattered, flushed | warp per cell (GPU, sorted)    |
| AVX lanes (planned)      | a cell's footprint per lane, summed, flushed  | per cell batches (CPU, sorted) |

The planned sinks are sized from the spec (its entries and their centerings' footprints), not
for a fixed four fields. At order 1 a primal direction's footprint from one cell is its 2 nodes, a
dual direction's 3 (which 2 depends on `delta < .5`): the union a cell's particles reach.

## The field sink's walk

A walk goes line by line along the last direction (`line_of`). At order 1 with the plain field
sink on an x86 host with FMA (`PLAMN_MESH_PAIR_FMA`), a line's two nodes are contiguous in every
field, and each field's pair takes one packed fma: lane by lane the same operation as node by node
(below). Inlined, the order 1 weights stay in registers as two different expressions (`1 - pos`,
`pos`), so the compiler does not pair the nodes by itself. Elsewhere (atomics, the device, other
orders) node by node.

## Floating point

Rounding is the code's, not the compiler's: with FMA contraction (g++'s C++ default, with
`-march=native`) a product may or may not be fused with its sum, differently per inlined copy of a
loop. So every node update is an explicit `mul_add` (damn's `core/math/fixed_fma.hpp`, `std::fma`
where there is FMA hardware: `PLAMN_HAVE_FAST_FMA`), and no compile flags are needed. With FMA
hardware:

- plain sink: `node = fma(w, W_last, node)`, or `fma(w W_last, factor, node)` with a factor;
- gather: each term fused with its sum, `z = fma(f, Wz, z)`, then y, then x;
- atomic sink: the product rounded, then added (an atomic add cannot fuse);
- the stencil's weights: every product summed through `mul_add` too (else two deposits of one
  particle, each with its own inlined `set`, may get weights an ulp apart).

Without it `mul_add` is `a * b + c`, unfused, and `scatterRoundsByOneRule` skips its node by node
check.

`tst/plamn/core/numerics/mesh/test_mesh_ops.cpp` pins the rule node by node, and compares with
the interpolator's kernels (bit equal through atomics, ulps apart otherwise: those round as the
compiler contracts them). The order of a sum over particles is the traversal's (and the sink's):
atomics leave it undetermined, the register / lane sinks sum before writing.
