# Particles depositor

`inc/plamn/core/numerics/particles_depositor/particles_depositor.hpp` deposits the moments
(particle density, flux) of a level's ion populations from their particles. As the movers
(`doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md`), a depositor
is chosen by a spec and works on the patches an accessor gives:

```cpp
core::ParticlesDepositor<Patch_t::depositor_spec, Accessor_t> depositor{accessor};
depositor.template operator()<core::ParticleType::Domain>().join();
```

| Part | What |
|---|---|
| `DepositorSpec` | the particles' `layout` and `alloc`, and `exec` (`ExecSpec`, as the movers'): `exec.serial` deposits the patches one after another on the calling thread, whatever the layout's depositor would do otherwise |
| `Accessor_t` | the patches: `size()`, `operator[](i)` a view with the patch's `layout` and `args` (its ions first), and optionally `zero_moments()`, zeroing every patch's domain moments at once: `simulator::LevelAccessor` (a level, zeroed per sets object), `simulator::PatchAccessor` (one patch) |
| `operator()<type>(args...)` | deposits, returns the depositor |
| `join()` | waits for the deposit (on the host, nothing: `operator()` returned once it was done) |
| `seconds()` | each patch's time in the last deposit (on the graph: its pieces', summed over the workers) |

What is deposited:

| `type`, args | Particles, weight |
|---|---|
| `ParticleType::Domain`, none | the domain particles, into moments zeroed first (the accessor's `zero_moments()`, else each patch's): the caller never zeroes them |
| `ParticleType::LevelGhost`, `alpha` | added to the moments: the level ghosts split from the coarser level at both ends of its step, weighted linearly in time: the old by `1 - alpha`, the new by `alpha` (a new level's first moments: `alpha` 0, the step's start) |

## Depositors

The domain particles of host SoAChunked and SoAChunkedWinTS arrays (`deposits_on_graph<spec>`:
CPU memory, not `exec.serial`) deposit a level's patches at once as one `damn::core::WorkGraph` (damn's
`doc/core/exec/work_graph.md`):

| | |
|---|---|
| boxes | the patches: each one's chunks' shell, its box and a cell around it |
| weights | particles a cell (`cell_range`), every population's |
| extent | the primal nodes a particle's moments reach: `stencil(0, 1)` at order 1, `stencil(1, 2)` at orders 2 and 3 |
| a piece | `Interpolating::particleToMesh_cells`: its cells' particles, cell by cell |

SoAChunkedWinTS deposits the same way, its boxes the tiles' arrays, halos included: a patch's
tiles are a group (`GroupedWeights`, damn's `core/exec/work_graph_weights.hpp`), as they share the
patch's fields, so the graph orders tiles where they meet. A halo holds the push's crossers until
the settle after this deposit ([tile_halos.md](../../data/particles/mutators/tile_halos.md)), so
a tile deposits them where they are.

The graph is rebuilt every step from the weights of the moment; what it and the weights keep is
kept between steps (static, one deposit at a time), so it stops allocating once grown.

Every other case (the other layouts, device memory, the level ghosts, `exec.serial`): each patch on
the calling thread, through `Interpolating` (`core/numerics/interpolator/interpolating.hpp`), whose
overloads per layout do the deposit (host SoAChunked: `particleToMesh_cells` over its shell).

The solver (`solver/hybrid/advance.hpp`, `initialize.hpp`) deposits a level through
`detail::deposit_level` (a `LevelAccessor`, each patch's `seconds()` into the decomposition log's
busy time; `exec.serial` under scope timing), except AoSMapped's host domain deposit and the time
interpolated level ghosts: a patch at a time through `detail::deposit_patch` in
`per_patch_threaded` (a patch a pool round robin, or serial with one pool of one thread).

`etc/bench/particles/bench_deposit_level.cpp` times a level's host domain deposit each way.
