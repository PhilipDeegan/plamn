# A simulation's levels made from python: `plamn.hier`

`plamn/hier.py` runs the simulator's initialization phases (`doc/simulator/initialization.md`)
from python, a level at a time, on a `Simulator` that is set up but not initialized. Hybrid
levels only.

```python
simulator = ph.Simulator(sim).setup()
hier.init_level(simulator, 0, [hier.domain_box(sim)],
                particles={"protons": lambda layout: pp.maxwellian(cpp, layout, "protons", entry)})
hier.init_level(simulator, 1, boxes)  # refined from level 0 as it now is
hier.finish_init(simulator)
simulator.run()
```

| Function | What |
|---|---|
| `domain_box(sim)` | level 0's box, `(lower, upper)` |
| `init_level(simulator, level, boxes, source=None, fields=None, particles=None)` | the level made over `boxes` (in its own index space), its fields from `fields` or `source`, its particles from `source` (`"functions"`, `"coarser"`; default: functions on level 0, coarser above), then `particles` (`{population: fn(layout) -> array}`) replacing those populations' domain particles patch by patch, then the moments |
| `finish_init(simulator)` | after the last level: the simulator initialized, its first diagnostics written |

A level's moments, E (from Ohm's law on level 0) and every finer level's particles follow the
particles set: a level 0 loaded from python with the input's own draws is the run's, bit for bit
(`tst/plamn/python/test_init_phases.py`).

## Bindings

A simulator module with the hybrid model (`src/python3/plamn_sim.cpp`):

| Name | What |
|---|---|
| `InitFrom` | `functions`, `coarser` |
| `Simulator.make_level(level, boxes)`, `init_fields(level, source)`, `init_particles(level, source)`, `init_moments(level)`, `finish_init()` | the phases; out of order they throw |
| `Simulator.init_phase(level)` | the level's phases done, 0 to 4 |

The wrangler's `getLayouts` and `setParticles`: `doc/src/python3/plamn_data_wrangler.md`.
