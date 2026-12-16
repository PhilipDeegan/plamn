# Particles without a simulation

A simulator module (`plamn_sim.md`) also builds particle arrays outside any simulation, and
loads them with the simulation's own Maxwellian initializer. A seeded load gives a simulation's
initial particles in the same cells, bit for bit, whatever the patch: the draws are keyed by
seed, population, level and cell.

```python
import plamn.particles as pp
from plamn import plamn_cpp_3_1_6_SoAChunked_CPU as cpp

pop = pp.population(3, "protons", density=n, vbulkx=vx, nbr_part_per_cell=100,
                    init={"seed": 12})
layout = pp.patch_layout(cpp, (0, 0, 0), (19, 19, 19), dx=(0.4, 0.4, 0.4))
particles = pp.maxwellian(cpp, layout, "protons", pop)
columns = particles.components()  # weight, iCell_*, delta_*, v_*: numpy views
```

## `plamn.particles`

| Function | What |
|---|---|
| `population(ndim, name, **declaration)` | a population's entry, as `MaxwellianFluidModel(name=declaration)` makes it: the same keys, defaults and checks (plamn's `density_background` and `draws` included), no `Simulation` needed |
| `patch_layout(module, lower, upper, dx, level=0, domain_origin=None, level_lower=None)` | the cells `lower..upper` of a level, their origin as a simulation's |
| `profiles(entry)`, `spec(name, entry)` | the entry's `MaxwellianProfiles` and `MaxwellianSpec`, as a simulation reads them from its input |
| `maxwellian(module, layout, name, entry)` | a new domain array of the module's, loaded |
| `from_arrays(module, layout, weight, icell, delta, v)` | a new domain array of the module's holding these particles (numpy-like: `(n)`, `(n, ndim)`, `(n, ndim)`, `(n, 3)`), all in the layout's cells, in any order |

A `MaxwellianFluidModel`'s `model_dict[name]` is an entry too.

## Bindings

`plamn_etc` (every module takes the same types):

| Name | C++ |
|---|---|
| `MaxwellianProfiles(density, bulk_velocity, thermal_velocity, magnetic_field=None)` | `core::MaxwellianProfiles`; python callables `f(x[, y[, z]])`, 3 per vector |
| `MaxwellianSpec(nppc, *, seed, basis, density_cut_off, density_background, population_name, over_alloc, draws)` | `core::MaxwellianSpec`, its defaults |
| `Basis`, `MaxwellianDraws` | the enums |

A simulator module with the hybrid model (`src/python3/plamn_particles.hpp`):

| Name | C++ |
|---|---|
| `PatchLayout(lower, upper, dx, origin, level=0)` | the module's `PatchLayout` (no tiling or clusters: damn's default tiling) |
| `make_particles(layout)` | a patch's domain array, as the simulation makes it (a chunked layout's gaps included); its class is the data wrangler's `ParticleArray` |
| `particles_from_arrays(layout, weight, iCell, delta, v)` | a domain array holding these particles (C contiguous: float64, int32, float64, float64), through `core::append_columns` (`doc/core/data/particles/appending.md`) |
| `MaxwellianInitializer(profiles, spec)` | `core::MaxwellianParticleInitializer`: `load(particles, layout)`, `nbr_particles(layout)` |

A chunked array's gaps are slots of weight 0: drop them before comparing arrays.
