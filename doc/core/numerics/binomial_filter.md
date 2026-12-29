# Binomial filter

`inc/plamn/core/numerics/binomial_filter/binomial_filter.hpp`: one pass of the (1/4, 1/2, 1/4)
filter in every direction, the fully kinetic model's smoothing of J and rho.

`BinomialFilter{}(layout, field)`, `on_components(layout, vecfield)`:

- on the field's domain box, on its own centering;
- reads one ghost layer each side, edges and corners included, and writes the domain only: fill
  the ghosts again before the next pass;
- a pass multiplies a mode by `prod_d cos^2(k_d dx_d / 2)`: constants are kept, the Nyquist mode
  removed;
- the tensor product as one sweep per direction, the intermediate sweeps in damn's per thread
  `Scratch` (no allocation once warm). Host memory.
