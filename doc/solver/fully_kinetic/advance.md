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

## Initialization

`inc/plamn/solver/fully_kinetic/initialize.hpp`, from `Simulator::initialize_fk_`: level 0 over
the domain, B from the input's profiles and E^{-1/2} = 0 (`fields_from_functions`), then every
population's domain particles drawn from its Maxwellian (`load_particles`), the draws taken as
x^0 and v^{-1/2}. The patches run on the thread pools unless a profile is Python, which holds
the GIL. A restart loads its levels instead.

On one level only (`Models::set_levels`). So there are no level ghosts, and no step to
synchronize with or reflux. The step keeps no state from its start (`prepare_step_`).

For now:

- the species' moments are not deposited, so the diagnostics offer `EM_B`, `EM_E` and `EM_B0`
  only, and particle diagnostics are refused at setup;
- non-periodic boundaries take no physical boundary condition;
- a restart holds B, E and every population's domain particles
  (`fully_kinetic::restart_names`).

The time step bound is the light wave's, cfl.wave / (c sqrt(sum 1/dx^2)), together with the
particles' bound when one is set.
