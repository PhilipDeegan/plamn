#ifndef PLAMN_MODELS_LEVEL_STORAGE_HPP
#define PLAMN_MODELS_LEVEL_STORAGE_HPP

// a plamn level's storage as damn's level sets (damn/amr/level_sets.hpp): laid out for the
//  build's options, the particle arrays per particle type their per patch stores

#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn/core/data/particles/particles_layout.hpp"

#include "damn/amr/level_sets.hpp"
#include "damn/amr/level_sets_resolver.hpp"
#include "damn/amr/patch_storage.hpp"

namespace plamn::models
{
// the build's: its dimension, allocator, and whether its layout tiles the fields
template<auto opts>
inline constexpr damn::amr::LevelSetsOptions level_sets_options{
    .dim        = opts.dimension,
    .alloc_mode = opts.alloc_mode,
    .tiled      = core::tiles_fields(opts.layout_mode),
};

// Particles: the particle arrays' types, a store each (core::LevelParticles), none without
template<auto opts, typename Scalar, typename... Particles>
using LevelSets
    = damn::amr::LevelSets<level_sets_options<opts>, Scalar, core::LevelParticles<Particles>...>;

template<auto opts, typename Types, typename Qty, typename... Particles>
using PatchStorage = damn::amr::PatchStorage<level_sets_options<opts>, Types, Qty,
                                             core::LevelParticles<Particles>...>;

} // namespace plamn::models

#endif // PLAMN_MODELS_LEVEL_STORAGE_HPP
