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

Only `fp64` builds so far: pushes and deposits compute in doubles; `Particles` asserts this.

`component_t<ComponentSpec>` is the stored type of one component.

## Building and choosing one

A module is built for one ions' precision, named after it when not the default:

```sh
./mkn.py --layout SoAChunked --delta fixed4 --v float   # --compute fp64 (the default)
# plamn_cpp_1_1_2_SoAChunked_CPU_ions_d_fixed4_v_float_fp64
```

A simulation asks for the same, and plamn's `cpp_lib` loads that module:

```python
ph.Simulation(..., model_layout="SoAChunked",
              particle_precision=ph.particle_precision(delta="fixed4", v="float"))
```

Encodings by name: `double`, `float`, `fixed<1-6>` (delta only), `trunc<2-8>`
(`plamn/particle_precision.py`, which checks them as `ParticleSpec::valid()` does and writes the
`SimOpts` initializer mkn.py generates).

## Layouts

Non-default specs build with the chunked SoA layouts only (`SoAChunked`, `SoAChunkedWinTS`, on
CPU and GPU_UNIFIED); `Particles` asserts this. Their delta and v columns hold the stored type.
Code that works on particles decodes once and encodes once:

- the CPU push decodes a block of each column into doubles, pushes, and encodes the live lanes
  back; double columns are loaded directly
- the device columns (`device_columns`) and their particle views decode on read and encode on
  store, so device pushes, deposits, splits and appends see doubles
- moves between chunks copy stored values as they are
- AMR device items (refinement, ghosts) carry each column at its stored width; a split decodes
  its parent and encodes its children
- restarts write columns without an HDF5 type as raw bytes (damn `r<bytes>:` columns); the python
  wrangler hands out decoded copies of them, double columns as views

## Species

`PLAMN_Types<opts>::Hybrid` has a particle array type per species: `IonParticles_t` from
`opts.species.ions`, `ElectronParticles_t` from `opts.species.electrons`, and `Particles_t` the
ions'. Electrons have their own spec for fully kinetic electrons, faster than the ions by about
sqrt(m_i / m_e), so they can keep doubles while the ions' storage shrinks. Nothing uses
`ElectronParticles_t` yet.
