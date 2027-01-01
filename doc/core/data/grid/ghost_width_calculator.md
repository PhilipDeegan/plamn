# Ghost widths

`inc/plamn/core/data/grid/ghost_width_calculator.hpp` derives the field and particle ghost widths
of both models at compile time.

## The allowed cell jump

`particle_allowed_cell_jump` (`PLAMN_PARTICLE_ALLOWED_CELL_JUMP`, default 2) is the most cells a
domain particle may move in one advance (two half pushes): a CFL for particles.

- A domain particle moving further throws (the cell jump limit).
- Level ghost particles leaving the particle ghost box are dropped.
- The particle and field ghost widths follow from it.

`PLAMN_PARTICLE_ALLOWED_CELL_JUMP=1` gives the narrower widths of jump 1, for `etc/compare/phare`.

`particle_half_push_limit` is how far past its cell's start a particle may be after a half push
(`|delta|`) before the Boris pusher throws: 2, or the allowed cell jump if larger. It
equals the jump by default; a jump of 1 keeps the limit at 2.

## Hybrid PIC

| Width | Interp 1 | Interp 2 | Interp 3 | From |
|---|---|---|---|---|
| `stencilReach` | 1 | 2 | 2 | the interpolation stencil outside a particle's cell, the worst of primal, dual and E's averaged weights (one dual node left of the primal ones), either side |
| `levelGhostParticleWidth` | 1 | 2 | 2 | level ghost particles' deposits reach every domain node of the level |
| `particleGhostWidth` | | | | `max(jump, levelGhostParticleWidth)`: level ghost particles, and domain particles that moved out by up to the jump |
| `nbrGhostsFromInterpOrder`, jump 1 | 2 | 4 | 4 | the phareh5 files' widths |
| `nbrGhostsFromInterpOrder`, jump 2 | 4 | 4 | 4 | the default |

A particle in cell `c` touches nodes `c - shift ... c - shift + order`, with `shift` from
`mesh::start_left_shift`; E's gather along its dual directions (the primal weights averaged to the
dual nodes, `mesh::Weighing::averaged`) touches the dual nodes `c - shift - 1 ... c - shift + order`
of the primal shift; hence the stencil reach.

The field ghost width is `particleGhostWidth + stencilReach`: particles in the particle ghost box
interpolate the mesh. It is rounded up to even, see [Even widths](#even-widths).

## MHD

`nbrGhostsFromReconstruction` is the reconstruction stencil width, rounded up to even
(Constant 2, Linear 2, WENO3 2, WENOZ 4, MP5 4):

- there is no layer for `J`: Ampere computes it on the ghost box shrunk by one, and only the non
  ideal electric field reads it, on the domain edges (the resistive term at the edge, Hall and
  the hyper-resistive Laplacian one cell away); the flux contributions project that field to
  the face, so they stay within the domain.
- A tagging criterion that reads further than the ghost width (the 1D default reads 3 cells)
  leaves that excess of cell layers untagged at each patch's border.

## Even widths

Both models round their ghost width up to even, so that the ghost box stays a union of whole
coarse cells (lower even, upper odd) at refinement ratio 2. The magnetic refinement's fill-box
round-out relies on it.
