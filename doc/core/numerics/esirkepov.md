# Esirkepov's current deposit

`inc/plamn/core/numerics/esirkepov/esirkepov.hpp`: the fully kinetic model's charge conserving
current (Esirkepov 2001, Comput. Phys. Commun. 135, 144).

| | |
|---|---|
| `Esirkepov<dim, order>{}.current(particles, J, to_local, dx, q, dt, back, front)` | J of each particle's straight motion from `x - back (dt/2) v` to `x + front (dt/2) v` |
| `.charge(particles, rho, to_local, dx, q, time_shift)` | `q w` at `x + time_shift v` |

- `back = front = 1` with particles at time n is the leapfrog's `J^n`; `back = 1, front = 0` the
  start up's half step.
- The charge at the segment's two ends and the current satisfy the discrete continuity equation to
  round off.
- The shapes are the moments' (`mesh::Weights`, `mesh::start_left_shift`: mesh_ops.md), the
  shifted cell and delta built from delta alone as `mesh::Stencil::set` does, so a particle's
  current does not depend on where its patch starts.
- J is Yee centred: along a direction of the grid dual in it and primal in the others, as the
  running sum of `-q w dx_d / duration dS_d <the other directions' shapes>`; along a direction the
  grid does not resolve primal, `q w v_c <the shapes>`. The shapes are linear in time along the
  segment.
- A particle moving a cell or more in dt along a resolved direction throws.
- Any particle layout, through `for_each_particle`. Host memory.
