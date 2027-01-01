#ifndef PLAMN_MODELS_FULLY_KINETIC_RESOURCES_HPP
#define PLAMN_MODELS_FULLY_KINETIC_RESOURCES_HPP

// a fully kinetic patch's resources as damn's schedules see them, by name, in a fixed order: the
//  same on every patch of the model: its grids (FKPatch::for_each_grid's order, each by its
//  view's name), then each species' populations' particle arrays


#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn/core/data/particles/particle_iteration.hpp"

#include "plamn/amr/resources.hpp"

#include "plamn/models/fully_kinetic/patch.hpp"

#include "damn/amr/untiled.hpp"

#include <array>
#include <cstddef>
#include <iterator>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

namespace plamn::models
{
template<typename Patch>
struct RestartPatch;

// fn(name, grid) for each field grid damn's schedules may move, by the name they know it as
template<auto opts>
void for_each_field_grid(FKPatch<opts>& patch, auto&& fn);

// every grid of a fully kinetic patch is fixed: the same as for_each_field_grid
template<auto opts>
void for_each_fixed_field_grid(FKPatch<opts>& patch, auto&& fn);

template<auto opts>
void for_each_resource(FKPatch<opts>& patch, auto&& fn);

// LevelData holds patches by unique_ptr
template<auto opts>
void for_each_resource(std::unique_ptr<FKPatch<opts>>& patch, auto&& fn);

// a restart's: the patch's, then each domain array's particles per cell where its slots hold
//  no cell
template<auto opts>
void for_each_resource(RestartPatch<FKPatch<opts>>& r, auto&& fn);



template<auto opts>
void for_each_field_grid(FKPatch<opts>& patch, auto&& fn)
{
    patch.for_each_grid([&](auto& grid) { fn(grid.name(), grid); });
}

template<auto opts>
void for_each_fixed_field_grid(FKPatch<opts>& patch, auto&& fn)
{
    for_each_field_grid(patch, fn);
}

template<auto opts>
void for_each_resource(FKPatch<opts>& patch, auto&& fn)
{
    using Patch    = FKPatch<opts>;
    auto const gw  = Patch::field_ghost_width;
    auto const pgw = Patch::particle_ghost_width;

    for_each_field_grid(patch, [&](std::string const& name, auto& grid) {
        damn::amr::field_resource_for<gw>(patch.untiled, name, grid, fn);
    });

    using core::ParticleArray;
    std::array<std::pair<ParticleArray, char const*>, core::particle_array_kinds> constexpr arrays{{
        {ParticleArray::domain, "_domain"},
        {ParticleArray::patch_ghost, "_patch_ghost"},
        {ParticleArray::level_ghost, "_level_ghost"},
        {ParticleArray::level_ghost_old, "_level_ghost_old"},
        {ParticleArray::level_ghost_new, "_level_ghost_new"},
    }};
    patch.for_each_species([&](auto& species) {
        for (std::size_t i = 0; auto& pop : species.populations)
        {
            for (auto const& [array, suffix] : arrays)
            {
                auto resource = amr::particle_resource<pgw>(species.particles(patch, array, i));
                fn(pop.name() + suffix, resource);
            }
            ++i;
        }
    });
}

template<auto opts>
void for_each_resource(std::unique_ptr<FKPatch<opts>>& patch, auto&& fn)
{
    for_each_resource(*patch, fn);
}

template<auto opts>
void for_each_resource(RestartPatch<FKPatch<opts>>& r, auto&& fn)
{
    for_each_resource(*r.patch, fn);
    r.patch->for_each_species([&](auto& species) {
        using Particles_t = std::remove_cvref_t<decltype(species)>::Particles_t;
        if constexpr (core::SlotCelledParticles_c<Particles_t>)
            for (std::size_t i = 0; auto& pop : species.populations)
            {
                amr::ChunkCountsResource<Particles_t> counts{
                    std::addressof(species.particles(*r.patch, core::ParticleArray::domain, i++))};
                fn(pop.name() + "_domain_counts", counts);
            }
    });
}

} // namespace plamn::models

#endif // PLAMN_MODELS_FULLY_KINETIC_RESOURCES_HPP
