# Marder divergence cleaning

`inc/plamn/core/numerics/marder/marder.hpp`: one step of Marder (Langdon) cleaning of E, for the
fully kinetic model.

    F  = div E - c2 rho     on rho's domain nodes (primal, where div E lies on Yee)
    E += d dt grad F        on each E component's domain nodes

with `c2 = (c/V_A)^2`. `Marder{c2, d}(layout, E, rho, dt)`.

- F diffuses: a mode is multiplied each step by `1 - d dt sum_i 4/dx_i^2 sin^2(k_i dx_i / 2)`.
  With the strength `s = d dt sum_i 2/dx_i^2`, `s <= 1` is stable and `s = 1/2` removes the grid
  scale mode in one step; `marder_coefficient(layout, s, dt)` gives `d`.
- The correction is a discrete gradient: its discrete curl is zero, B is not touched.
- F reads one ghost layer of E; E's ghosts are filled again after. F is in damn's per thread
  `Scratch`. Host memory.
