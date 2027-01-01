# Level particles

`inc/plamn/core/data/particles/level_particles.hpp`: a level's particle arrays, owned by the
level, not by its patches.

A population has five arrays on a patch (`ParticleArray`):

| Array | What |
|---|---|
| `domain` | its particles in the patch's physical domain |
| `patch_ghost` | from neighbour patches of the same level |
| `level_ghost` | from the coarser level, at the coarse-fine boundary, now |
| `level_ghost_old`, `level_ghost_new` | the same at a coarser step's start and end |

`LevelParticles<Particles>` holds one vector per array kind. A slot's populations are one after
another in each: slot `s`, population `p` at `s * pops + p`. Slots are the level's sets' slots
(`doc/models/level_sets.md`): `LevelSets<opts, Scalar, Particles...>` holds a `LevelParticles`
per particle type, a per patch store of damn's level sets, kept slot for slot:

- `layout` / `place`: the vectors grown to the slots there are, the new slots' arrays unmade
- the patch made at a slot makes its arrays there (`HybridPatch::make_particles_`: the layout's
  box, a chunked domain's slack): the level does not know the particles' layout
- `free`: the slot's arrays gone
- `take`: the arrays moved with their patches' slots from other sets

Growing a vector moves the arrays (`Particles` objects), not their particles: nothing holds an
array's address. An ion population's view (`PopulationParticles`: the level, the slot, the
population) looks its arrays up on each access, so it stays valid however the vectors change.
`HybridPatch::particles(array, pop)` is the same lookup for the AMR accessors
(`amr/particle_access.hpp`, `models/hybrid/resources.hpp`).
