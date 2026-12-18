# A simulation's levels made from python: `plamn.hier`

`plamn/hier.py` runs the simulator's initialization phases (`doc/simulator/initialization.md`)
from python, a level at a time. Hybrid levels only, at two levels of abstraction: level objects
declared on the simulation, each initializing itself, or the phases by hand.

## Levels declared on the simulation

```python
sim = ph.Simulation(...)  # no refinement_boxes
ph.MaxwellianFluidModel(protons={...})
sim.add_level(hier.HybridLevel())  # level 0: the domain, the input's Maxwellian
sim.add_level(hier.HybridLevel([((10,), (29,))]))  # refined from level 0
sim.add_level(hier.HybridLevel([((30,), (49,))], initialize="maxwell", protons={...}))
ph.Simulator(sim).run()
```

`HybridLevel(boxes=None, initialize=None, **populations)`:

| | What |
|---|---|
| `boxes` | `(lower, upper)` each, in the coarser level's cells, as `refinement_boxes`; none on level 0 (the domain) |
| `initialize="maxwell"` | every population's Maxwellian load at this level's resolution (its draws keyed by the level), from its declaration here (`protons={...}`, as `MaxwellianFluidModel`'s) or else the input's. Level 0's default |
| `initialize="refine"` | the particles split from the coarser level's. A finer level's default |
| `initialize=fn(layout, population) -> array` | any particles (`plamn.particles`), patch by patch |

The fields are level 0's from the input's functions, a finer level's refined from the coarser
one. `Simulation.add_level(level)` takes them in order from level 0: it writes the level's boxes
into `refinement_boxes` (so levels are added or `refinement_boxes` given, not both;
`refinement="boxes"`) and raises `max_nbr_levels` to the count. The `Simulator`'s `initialize`
then calls each level's `init(simulator, level)`, then `finish_init`, from level 0 again
(`reset_init`) if called after a failed attempt; regrids are as for any run, and a restart loads
every level from its file (the declarations are not run). The population names are the input
model's: a maxwell level loads every population, those not declared on it from the input's.

## The phases by hand

On a `Simulator` set up but not initialized, with `refinement_boxes` or not (its levels are those
made here):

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
| `Simulator.make_level(level, boxes)`, `init_fields(level, source)`, `init_particles(level, source)`, `init_moments(level)`, `finish_init()` | the phases; out of order they throw. `reset_init()`: a failed attempt's levels and phases dropped |
| `Simulator.init_phase(level)` | the level's phases done, 0 to 4 |

The wrangler's `getLayouts` and `setParticles`: `doc/src/python3/plamn_data_wrangler.md`.
