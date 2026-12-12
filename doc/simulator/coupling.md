# MHD to hybrid coupling

`inc/plamn/simulator/coupling.hpp` holds what crosses the model boundary (`AMR/max_mhd_level`)
from an MHD level to the hybrid level over it. Coupled runs have no `etc/compare/phare`
reference.

## Pieces

| Function | What |
|---|---|
| `to_mhd_coarse(pairs)` | a hybrid level's pairs as read from the MHD level under it: the coarse names as MHD holds them |
| `prim_pairs()` | MHD's primitives (`rho`, `V`, `P`) into the hybrid patch's cell centred `mhd_rho`, `mhd_V_x`, ..., `mhd_P` (its `over_mhd`: the `hybrid_coupling` set, only the hybrid level over MHD has it) |
| `spawn(patch, cells, ...)` | each population's particles in `cells`, from the scratch values |

## Names across the boundary

B and E sit on the same staggered grid in both models, so only their names change:

| Hybrid | MHD |
|---|---|
| `EM_B_x` | `B_x` |
| `EM_B_old_x` | `B_old_x` |
| `EM_E_x` | `E_x` |
| `EM_E_old_x` | `E_old_x` |

## Spawning particles

From the MHD primitives on the patch's `over_mhd`, per cell:

- density `n = rho / m`, bulk velocity `V`;
- an isotropic Maxwellian of the ion pressure `Pi = max(P - Pe, 0)`, with `Pe = Te q n`
  (isothermal electrons).

There is one ion population for now: MHD's `rho` is that species' mass density.

The random streams of a spawn start from the population's seed, salted
so they differ from the root loader's and from other spawns of the same cells (a coarse step's
new level ghosts are salted by its end time's bits).

## Feedback (hybrid to MHD)

None yet: the MHD cells under the hybrid level evolve their own copy, and what the hybrid does
never reaches them (#238). What it will feed back is picked per model boundary from pieces,
`simulation/AMR/coupling/<field>` (python: `Simulation(coupling=dict(...))`), read into
`coupling::Spec` (`inc/plamn/simulator/coupling_spec.hpp`): `feedback` (none, sync, reflux,
both), `area` (boundary, band of `band_cells`, level), `reflux` (redo_step, band_correction),
`pressure`, `mass`, `momentum`, `energy`, `timing`. Anything but `feedback=none` is refused
until built.

`Simulator::composite_totals()` (`simulator_budget.hpp`) measures it: per level, mass,
momentum and energy over the cells the next level does not cover. MHD's from `rho`, `rhoV`,
`Etot`; the hybrid's from its particles, B^2 / 2 and (over MHD) the isothermal electrons'
Pe / (gamma - 1), so its energy compares with `Etot`. `etc/experiments/coupling/budget.py`
prints their drift for a plasma drifting through the hybrid level, with a density bump in
pressure balance if asked. Without feedback a structure crossing it leaves no lasting drift:
MHD's own copy comes out the other side, the hybrid's is dropped; the totals differ only while
the models do (about 1e-2 at the exit, at 100 ppc's noise of about 5e-3).
