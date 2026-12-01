# External magnetic field

`inc/plamn/core/models/external_field.hpp` holds the input's external magnetic field B0, declared
with pyphare's `DipoleExternalField` or `UserDefinedExternalField` (written under
`simulation/external_field`). Without either, nothing is allocated for it.

## B0 from a vector potential

B0 is the discrete curl of a vector potential A0, so its discrete divergence is zero to round
off. A0 is laid on E's centering over the ghost box of the patch (or tile), then curl A0 is set on
every node of B0's ghost box. Each derivative in curl A0 is along a primal direction of A0 and
lands on a dual node, of which there is one fewer, so the stencil stays inside A0's ghost box.

| Type | A0 |
|---|---|
| dipole (2D, 3D) | 3D: m x r / (4 pi \|r\|^3); 2D (a line dipole): its z component (m x r)_z / (2 pi \|r\|^2); \|r\| taken at least the radius, so B0 is uniform within it (2 m / (4 pi R^3), m / (2 pi R^2)); a point dipole (radius 0) gives 0 at its own position |
| user defined | the user's functions of space and time, one per component (`SpaceTimeFunction`: the coordinates, one per dimension, then t) |

A user defined field depends on time when the input gives dA0/dt: dB0/dt = curl dA0/dt is then
held too. A dipole does not.

## In the simulator

Every hybrid and MHD patch holds `EM_B0_{x,y,z}` (and `EM_dB0dt_{x,y,z}` when the field depends
on time) when the field is declared, slices of its level's `external_field` set
(doc/models/level_sets.md). The simulator sets them on a level's patches at time t:

- once a level is made: initialization, a level a regrid makes, a restart's levels;
- once a level moves: a regrid onto new boxes, a rebalance of level 0 (new cells have nothing to
  refine B0 from);
- after each step of the level, when the field depends on time (at the step's end).

B0 is not stored in restarts: a restart sets it from its own input, which may declare, change or
drop the field. Diagnostics write it as `EM_B0` (`ElectromagDiagnostics(quantity="B0")`), python
reads it with a patch level's `getB0(c)`.

Nothing reads B0 yet: the solvers do not use it.
