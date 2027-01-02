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

A feedback changes the MHD step the level ghosts came from. After it (synchronization), the
level's primitives over MHD and its level ghosts are rebuilt from the corrected state, with the
same salt (`Simulator::level_ghosts_over_mhd_`). The next step's old ghosts and old primitives are
then the corrected step's. A restart rebuilds them the same way from the restored MHD level (the
hybrid level over MHD splits no level ghosts from it). So a restarted coupled run continues bit for
bit as the run not stopped, with or without feedback (`test_coupled.py`'s
`test_a_restart_continues_as_the_run`).

## Feedback (hybrid to MHD)

Without it (`feedback=none`, the default) the MHD cells under the hybrid level evolve their own
copy, and what the hybrid does never reaches them (#238). What it will feed back is picked per model boundary from pieces,
`simulation/AMR/coupling/<field>` (python: `Simulation(coupling=ph.coupling(mode=<feedback>, ...))`,
`plamn/coupling.py`, the feedback its mode, or a dict of the same arguments: [knobs.md](knobs.md)), read into
the input's `Coupling` (`inc/plamn/input/coupling.hpp`, `coupling::Spec` in the simulator): `feedback` (none, sync, reflux,
sync_and_reflux), `area` (boundary, band of `band_cells`, level), `reflux` (redo_step, band_correction),
`pressure`, `mass`, `momentum`, `energy`, `timing`. Any feedback needs a periodic domain for
now (its boundary meets no physical one). `area` is the reflux's (the sync covers every cell
under the hybrid level); `band` is refused until built. A reflux needs `reflux=redo_step`,
`mass=moments`, `timing=end_of_substep` for now (the others refused).

`area=boundary` (the default): the hybrid's flux sums only on the faces of its level's border
(`coupling::LevelEdge`: the cells touching a point along its primal directions partly in the
level, partly not; built each coarser step), and at the reflux MHD's own step fluxes and E are
first refined into the sums everywhere else (`ExceptOnEdge`), so the coarsening gives them back
there: only the border's are the hybrid's. `area=level`: every face and edge under the level.

The reflux (`feedback=reflux`): each substep of the hybrid level over MHD adds its fluxes on its
faces, weighted by the substep's share of the coarser step, into its `hybrid_reflux` set (only
when refluxing): rho V; rho V V + the ions' pressure (`trace`: Pi on the diagonal, `tensor`: the
thermal tensor) + Pe (`momentum=with_pe`) + B^2 / 2 - B B; (rho V^2 / 2 + the ions' thermal
energy) V + the ions' pressure's work + gamma / (gamma - 1) Pe V + E x B, without the ions' heat
flux (`energy=none`: MHD keeps its own), E the substep's average (`EMAvg_E`, Faraday's). The
momentum tensor's level ghosts are interpolated between their coarser step's start and end
(after the level's last substep, `ghosts_swapped`: its end's). At the
MHD step's end these sums and the hybrid's E sum replace the MHD level's step fluxes and E under
the hybrid level, and the MHD step is redone from its old state (`solver::mhd::redo_step`, the
MHD-MHD reflux's); with `sync_and_reflux` the sync follows. Either way the MHD level then adds
its own step to its coarser MHD level's sums, if any.

The sync (`feedback=sync`), at the end of each MHD step under the hybrid level: the hybrid
level's `hybrid_sync` set (only when synced) gets, per cell, the means of its node moments, rho
and rho V (the nodes' rho V, not the means' product), and Etot = rho V^2 / 2 + the ions' thermal
energy + Pe / (gamma - 1) + B^2 / 2, from the momentum tensor M (computed) and the isothermal
electrons' Pe = Te n_e. The ions' thermal energy by `pressure`: `trace` (and `tensor`, a flux's
only) 3 Pi / 2 with Pi = tr(M - rho V V) / 3 over gamma - 1, `three_halves` tr(M - rho V V) / 2;
equal at gamma 5 / 3. These and B (`EM_B`, faces as MHD's) are averaged onto the MHD cells and
faces under the level, then MHD's ghosts filled. The tensor has only the domain particles'
deposits: the nodes on the level's border miss the level ghosts'. A sync without reflux leaves
the boundary's fluxes unmatched. B's coarse faces on the level's border take the fine ones too,
which the uncovered MHD cells beside them share: div B there is the reflux's (E) to keep (2D,
3D; 1D's Bx is constant).

`Simulator::composite_totals()` (`simulator_budget.hpp`) measures it: per level, mass,
momentum and energy over the cells the next level does not cover. MHD's from `rho`, `rhoV`,
`Etot`; the hybrid's from its particles, B^2 / 2 and (over MHD) the isothermal electrons'
Pe / (gamma - 1), so its energy compares with `Etot`. `etc/experiments/coupling/budget.py`
prints their drift for a plasma drifting through the hybrid level, with a density bump in
pressure balance if asked. Without feedback a structure crossing it leaves no lasting drift:
MHD's own copy comes out the other side, the hybrid's is dropped; the totals differ only while
the models do (about 1e-2 at the exit, at 100 ppc's noise of about 5e-3).

The sync and the reflux read the hybrid level by AMR index (`coupling::At`, `HybridFields`): its
population's density and flux, B, E, the ions' charge density, leased for reading, their outputs
leased for filling (`Simulator::with_hybrid_fields_`), the momentum tensor's scratch grids leased
from the patch's pool: a tiled layout's untiled temporaries. A coupled tiled build needs the MHD
solver on tiles too (#241).
