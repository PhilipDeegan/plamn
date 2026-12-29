# Ampère–Maxwell

`inc/plamn/core/numerics/ampere_maxwell/ampere_maxwell.hpp`: the fully kinetic model's electric
field, `E += dt (c/V_A)^2 (curl B - J)` in normalized units (lengths in ion inertial lengths, speeds in Alfvén speeds).

| | |
|---|---|
| `AmpereMaxwell{}(ijk, Ec, Jc, curlBc, coef)` | one component at one point, `coef = dt (c/V_A)^2` |
| `AmpereMaxwellTransformer{}(layout, B, J, E, dt, c2)` | over each E component's domain box; where and how it runs: `field_transform.hpp` |

E's ghosts are not written: the ghost fill follows.
