# Particle precision

`inc/plamn/core/data/particles/particle_spec.hpp`

How a species' particles are stored and what they compute in, fixed at compile time:
`ParticlesOptions::particle` for one particle array, `SimOpts::species` for a simulation.

```c++
struct ComponentSpec { Encoding encoding = Encoding::Double; std::uint8_t bytes = 8; };
struct ParticleSpec  { ComponentSpec delta{}; ComponentSpec v{}; ComputeReal compute = fp64; };
struct SpeciesSpecs  { ParticleSpec ions{}; ParticleSpec electrons{}; };
```

The defaults are doubles throughout: today's particles.

## Encodings

| `Encoding` | Storage | Bytes | Components |
|---|---|---|---|
| `Double` | `double` | 8 | delta, v |
| `Float` | `float` | 4 | delta, v |
| `FixedPoint` | mkn.kul `FixedPoint<bytes>`: [0, 1) in `8 * bytes` bits | 1 to 6 | delta |
| `Truncated` | mkn.kul `Truncated<double, bytes>`: a double's top bytes, its exponent whole | 2 to 8 | delta, v |

`compute` is the real type pushes and deposits run in: `fp32` only with both components stored
as `Float`. `ParticleSpec::valid()` checks these.

Only the default builds so far: `Particles` asserts `particle.is_default()`.

## Species

`PLAMN_Types<opts>::Hybrid` has a particle array type per species: `IonParticles_t` from
`opts.species.ions`, `ElectronParticles_t` from `opts.species.electrons`, and `Particles_t` the
ions'. Electrons have their own spec for fully kinetic electrons, faster than the ions by about
sqrt(m_i / m_e), so they can keep doubles while the ions' storage shrinks. Nothing uses
`ElectronParticles_t` yet.
