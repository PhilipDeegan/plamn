# MHD time integration

`inc/plamn/core/numerics/time_integrator/mhd_time_integrator.hpp` integrates the MHD equations on
one level: Euler, TVDRK2, TVDRK3 and SSPRK4_5. Its operation order is fixed for bit equal
comparisons (`etc/compare/phare`) in the same floating point context (see the tests).

## The level

The integrators take the level through an adapter giving:

| Call | Effect |
|---|---|
| `level.per_patch(fn)` | `fn(patch)` for every local patch |
| `level.fill_state_ghosts(s, t)` | the patch and level ghosts of every patch's `states[s]` (rho, rhoV, B, Etot) at time `t` |
| `level.fill_electric_ghosts(t)` | the same for every patch's `E` |

## A patch

A patch has the members:

| Member | Content |
|---|---|
| `layout` | the patch's layout |
| `states` | indexable, of `MHDState` (`core/models/mhd_state.hpp`): `[0]` is the state advanced, the others the integrator's stages (`n_states` of them in all) |
| `E` | the constrained transport E of the last fluxes computed. There is one: each E is used right after it is computed |
| `fluxes`, `ct` | `[3]` `MHDFaceFluxes` and `[3]` `MHDFaceCT`, of the last fluxes computed |
| `butcher`, `butcherE` | `[3]` `MHDFaceFluxes` and an E: the step's weighted sums of fluxes and E, what a coarser level is synchronised with |

Per patch work goes through the transformers: tiled patches are computed tile by tile. The
butcher sums and the RK blends run on the host; running them as the level transformer's pool
tasks is still to do.

## Steps

`MHDSteps` holds the steps the integrators are made of, each over the whole level.

- `compute_fluxes(level, s, t)`: from `states[s]`, to primitive, Godunov per direction, to
  conservative (rhoV and Etot are recomputed from V and P), constrained
  transport; then E's ghosts. A non ideal level (Hall, the input's `hall`, a run time choice; or
  dissipation) computes J and the non ideal E every time (below); the Godunov faces and the
  constrained transport are ideal.
- `euler_using(level, si, so, E_of, fluxes_of, t, dt)`: `states[so] = states[si] - dt div(F)`,
  B by Faraday with E, then `states[so]`'s ghosts. `E_of` and `fluxes_of` select the E and the
  fluxes used: the last computed, or the butcher sums. `so` may be `si`.
- `euler`: `compute_fluxes`, then `euler_using` with them.
- `assign_butcher(level, coef)`: `butcher = coef * (fluxes, E)` on every point, a step's first
  sum. Resetting to 0 then adding the product gives the same bits (`0 + x == x`) except for the
  sign of a zero.
- `accumulate_butcher(level, coef)`: `butcher += coef * (fluxes, E)`.
- `rk_blend(level, dst, {w_j, s_j}...)`: `states[dst] = sum_j w_j states[s_j]` on the domain,
  no ghosts.

## Non ideal E

With Hall, a resistivity `eta` or a hyper resistivity `nu`, J and the non ideal E are the
patch's `J` and `E_nonideal`, on the edges:

$$
E_{nonideal} = \eta J - c \nabla^2 J + E_{Hall}, \qquad
c = \begin{cases} \nu & \text{constant} \\ \nu\, \Delta x^2 \left(\frac{|B|}{\rho} + 1\right) & \text{spatial} \end{cases}
$$

with `dx` the smallest mesh size and B and rho projected onto the E component, in that order.

The Hall term (`constrained_transport/hall_electric_field.hpp`) is `(J x B) / rho` in an energy
neutral form: each product `J_a B_b / rho` is formed on the face that stores `B_b` (J and rho
projected there), then averaged to the edge,

$$
E_{Hall,c} = P_{B_b \to E_c}\left(\frac{P(J_a) B_b}{P(\rho)}\right)
           - P_{B_a \to E_c}\left(\frac{P(J_b) B_a}{P(\rho)}\right), \quad (c, a, b) \text{ cyclic}
$$

so the two components `B_b` enters share one coefficient `B_b / rho` and their work cancels:
the sum over the edges of `J . E_Hall` is 0 (test: `test_hall_electric_field.cpp`). With
uniform B and rho it is the plain edge projection. The Riemann solvers solve ideal MHD only; no
current is reconstructed to the faces.

The non ideal E is added to the constrained transport E (in 1D `E_x` is only this: the
constrained transport gives 0) and works on the face fluxes (`non_ideal_fluxes_`): `F_Etot`
gets E x B along the face's normal, projected onto the face. There is no `F_B`: B is evolved by
Faraday.

Hall makes the grid scale operator stiffer: with uniform B, a time step
`dt <= rho_I rho / (|B| sum_d 4 / dx_d^2)`, `rho_I` the integrator's imaginary reach (TVDRK3
`sqrt(3)`, SSPRK4_5 3.278). Euler and TVDRK2 have none: Hall without hyper resistivity is
unstable at the grid scale with them, for any time step.

## Integrators

Each integrator's `operator()(level, t0, t1)` advances every patch's `states[0]` from `t0` to
`t1`: `EulerIntegrator`, `TVDRK2Integrator`, `TVDRK3Integrator` and `SSPRK4_5Integrator`.
