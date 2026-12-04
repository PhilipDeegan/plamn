# Particles depositor

`inc/plamn/core/numerics/particles_depositor/particles_depositor.hpp` deposits the moments
(particle density, flux) of a level's ion populations from their particles. As the movers
(`doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md`), a depositor
is chosen by a spec and works on the patches an accessor gives:

```cpp
core::ParticlesDepositor<Patch_t::depositor_spec, Accessor_t>{accessor}(core::DomainDeposit{}).join();
```

| Part | What |
|---|---|
| `DepositorSpec` | the particles' `layout` and `alloc`, and `exec` (`ExecSpec`, as the movers'): `exec.serial` deposits the patches one after another on the calling thread, whatever the layout's depositor would do otherwise |
| `Accessor_t` | the patches: `size()`, `operator[](i)` a view with the patch's `layout` and `args` (its ions first): `simulator::LevelAccessor` (a level), `simulator::PatchAccessor` (one patch) |
| `operator()(what)` | deposits into the moments as they are (zeroing them is the caller's), returns the depositor |
| `join()` | waits for the deposit (on the host, nothing: `operator()` returned once it was done) |

What is deposited:

| `what` | Particles, weight |
|---|---|
| `DomainDeposit{}` | the domain particles |
| `LevelGhostDeposit{}` | the old level ghosts (a refined level's first moments) |
| `LevelGhostsInTime{alpha}` | the old level ghosts by `1 - alpha`, the new by `alpha`: the level ghosts split from the coarser level at both ends of its step, at a time between |

## Depositors

Every layout has one depositor now: each patch on the calling thread, through `Interpolating`
(`core/numerics/interpolator/interpolating.hpp`), whose overloads per layout do the deposit. The
solver (`solver/hybrid/advance.hpp`, `initialize.hpp`) deposits a patch at a time through
`detail::deposit_patch`, in its own loops over the level's patches (threaded or not as they are,
timed for the load balancing).
