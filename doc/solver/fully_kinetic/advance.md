# Fully kinetic step

`inc/plamn/solver/fully_kinetic/level_steps.hpp`: `fully_kinetic::advance(model, level, t, dt)`,
one level's step, leapfrog. It starts from B^n and E^{n-1/2}, with the particles at x^n and
v^{n-1/2}:

1. J^n by Esirkepov ([esirkepov.md](../../core/numerics/esirkepov.md)), each particle's straight
   motion from x^n - v dt/2 to x^n + v dt/2, and rho^{n-1/2} at x^n - v dt/2. Every species'
   domain particles deposit, then the patches' ghost nodes' shares are summed into the patches
   owning them (`FK_J`, `FK_rho`). J is then filtered `current_filter_passes` times
   ([binomial_filter.md](../../core/numerics/binomial_filter.md)), with its ghosts filled before
   each pass.
2. When `divergence_cleaning` is above 0, rho is filtered the same way, and E^{n-1/2} is cleaned
   once with it ([marder.md](../../core/numerics/marder.md)).
3. E^{n+1/2} = E^{n-1/2} + dt c^2 (curl B^n - J^n)
   ([ampere_maxwell.md](../../core/numerics/ampere_maxwell.md)).
4. B^{n+1/2} = B^n - dt/2 curl E^{n+1/2}, into `EM_B_half`.
5. Each species of each patch is pushed in E^{n+1/2} and B^{n+1/2} (`em_half`), by its own mover
   (`SpeciesAccessor`), giving x^{n+1} and v^{n+1/2}. The particles that left their patch then go
   to the domain of the patch owning their cell (`ParticleRoutes`, per species), and the patch
   ghosts are emptied.
6. B^{n+1} = B^{n+1/2} - dt/2 curl E^{n+1/2}.

A field's ghosts are filled from the patches owning them after each change (`FK_EM_E`,
`FK_EM_B_half`, `FK_EM_B`); the setup registers these keys (`Simulator::setup_fk_`). The per
patch work runs on the thread pools (`FKLevel::per_patch_threaded`); the push does so only when
both species' movers are per patch.

After the step every population's moments are deposited from its domain particles, and each
species' totals computed from them (`fully_kinetic::level_moments`): the diagnostics' only. The
step deposits its own J and rho.

## Initialization

`Simulator::initialize_fk_`, level 0 over the domain:

1. The input is checked against the scheme (`fully_kinetic::check_setup`, the profiles at the
   cell centres). Refused: a charge density at the start above 1e-6 of the largest sum of
   |q| n (E^0 is 0, so a charge present at the start is a frozen background the fields never
   see), (w_p dt/2)^2 + c^2 dt^2 sum 1/dx^2 at 1 or more (the leapfrog is unstable), a bulk
   velocity crossing a cell in a step. Warned of (rank 0): w_p dt above 0.2, a species'
   cyclotron frequency times dt above 0.3, its thermal tail crossing a cell in a step,
   (|v_bulk| + 3 v_th) / c above 0.3 (the pusher is not relativistic), dx above 3 Debye lengths
   of the lightest species.
2. B from the input's profiles (`fields_from_functions`).
3. Every population's domain particles from its Maxwellian (`load_particles`), as x^0 and
   v^{-1/2}.
4. E^{-1/2} from E^0 = 0: Ampere-Maxwell back by dt/2 with B^0 and the current of the particles'
   backward half segment, x^0 - v dt/2 to x^0, filtered as the step's
   (`start_electric`).
5. The moments, as after a step.

The patches run on the thread pools unless a profile is Python, which holds the GIL. A restart
loads its levels instead, then fills their fields' ghosts.

The time step is constant (E is staggered by dt/2), and the domain periodic: either otherwise is
refused at setup.

On one level only (`Models::set_levels`). So there are no level ghosts, and no step to
synchronize with or reflux. The step keeps no state from its start (`prepare_step_`).

For now:

- the diagnostics offer `EM_B`, `EM_E`, `EM_B0`, each species' totals (`/ions/...`,
  `/electrons/...`) and every population's moments (`/ions/pop/<name>/...`); particle
  diagnostics are refused at setup;
- a restart holds B, E and every population's domain particles
  (`fully_kinetic::restart_names`).
