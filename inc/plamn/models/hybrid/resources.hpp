#ifndef PLAMN_MODELS_HYBRID_RESOURCES_HPP
#define PLAMN_MODELS_HYBRID_RESOURCES_HPP

// a hybrid patch's resources as damn's schedules see them, by name, in a fixed order: the same on
//  every patch of the model (grid_table): doc/models/hybrid/patch.md

#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn/core/data/particles/particle_iteration.hpp"

#include "plamn/amr/resources.hpp"
#include "plamn/amr/untiled.hpp"

#include "plamn/models/hybrid/patch.hpp"
#include "plamn/models/hybrid/sets.hpp"

#include "damn/amr/level_data.hpp"

#include <array>
#include <cstddef>
#include <iterator>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

namespace plamn::models
{
namespace detail
{
    std::array<char const*, 3> constexpr inline xyz{"_x", "_y", "_z"};

    void vector_grids(std::string const& name, auto& grids, auto&& fn)
    {
        for (std::size_t i = 0; i < 3; ++i)
            fn(name + xyz[i], grids[i]);
    }
} // namespace detail

// fn(name, grid) for each of the patch's own field grids (scratch grids apart), in a fixed
//  order: the same on every patch of the model (grid_table)
template<auto opts>
void for_each_fixed_field_grid(HybridPatch<opts>& patch, auto&& fn)
{
    detail::vector_grids("EM_B", patch.emB, fn);
    detail::vector_grids("EM_E", patch.emE, fn);
    detail::vector_grids("EMPred_B", patch.predB, fn);
    detail::vector_grids("EMPred_E", patch.predE, fn);
    detail::vector_grids("EMAvg_B", patch.avgB, fn);
    detail::vector_grids("EMAvg_E", patch.avgE, fn);
    detail::vector_grids("EM_E_old", patch.oldE, fn);
    detail::vector_grids("EM_B_old", patch.oldB, fn);
    detail::vector_grids("EM_fluxSum_E", patch.fluxSumE, fn);
    if (patch.external_Bxyz) // every patch of the model or none: the input's
        detail::vector_grids("EM_B0", *patch.external_Bxyz, fn);
    if (patch.external_dBdtxyz)
        detail::vector_grids("EM_dB0dt", *patch.external_dBdtxyz, fn);

    fn("ions_charge_density", patch.chargeDensity);
    detail::vector_grids("ions_charge_flux", patch.chargeFlux, fn);
    detail::vector_grids("ions_charge_fluxE", patch.chargeFluxE, fn);

    fn("Pe", *patch.electronPressure);
    patch.for_each_electron_grid(fn);

    for (std::size_t i = 0; auto& ion_pop : patch.ions)
    {
        auto const& name = ion_pop.name();
        auto& pop        = patch.populations[i++];
        fn(name + "_density", pop->density);
        fn(name + "_charge_density", pop->charge_density);
        detail::vector_grids(name + "_flux", pop->flux, fn);
        detail::vector_grids(name + "_fluxE", pop->fluxE, fn);
    }
    if (patch.over_mhd) // last: the other patches' indices unchanged (one level's only)
        for (std::size_t i = 0; i < patch.over_mhd->size(); ++i)
            fn(hybrid::mhd_prim_names[i], (*patch.over_mhd)[i]);
}

// fn(name, grid) for each field grid damn's schedules may move, by the name they know it as
template<auto opts>
void for_each_field_grid(HybridPatch<opts>& patch, auto&& fn)
{
    for_each_fixed_field_grid(patch, fn);
    for (auto& [name, grid] : patch.scratch)
        fn(name, grid);
}

template<auto opts>
void for_each_resource(HybridPatch<opts>& patch, auto&& fn)
{
    using Patch    = HybridPatch<opts>;
    auto const gw  = Patch::field_ghost_width;
    auto const pgw = Patch::particle_ghost_width;

    for_each_field_grid(patch, [&](std::string const& name, auto& grid) {
        amr::field_resource_for<gw>(patch.untiled, name, grid, fn);
    });

    using core::ParticleArray;
    std::array<std::pair<ParticleArray, char const*>, core::particle_array_kinds> constexpr arrays{{
        {ParticleArray::domain, "_domain"},
        {ParticleArray::patch_ghost, "_patch_ghost"},
        {ParticleArray::level_ghost, "_level_ghost"},
        {ParticleArray::level_ghost_old, "_level_ghost_old"},
        {ParticleArray::level_ghost_new, "_level_ghost_new"},
    }};
    for (std::size_t i = 0; auto& pop : patch.ions)
    {
        for (auto const& [array, suffix] : arrays)
        {
            auto resource = amr::particle_resource<pgw>(patch.particles(array, i));
            fn(pop.name() + suffix, resource);
        }
        ++i;
    }
}

// LevelData holds patches by unique_ptr
template<auto opts>
void for_each_resource(std::unique_ptr<HybridPatch<opts>>& patch, auto&& fn)
{
    for_each_resource(*patch, fn);
}

// a patch as a restart reads and writes it: its resources, and the domain arrays' particles per
//  cell where their slots hold no cell. Not among the patch's own resources: regrid would move
//  them as box data
template<typename Patch>
struct RestartPatch
{
    Patch* patch;
};

template<auto opts>
void for_each_resource(RestartPatch<HybridPatch<opts>>& r, auto&& fn)
{
    for_each_resource(*r.patch, fn);
    using Particles_t = HybridPatch<opts>::Particles_t;
    if constexpr (core::SlotCelledParticles_c<Particles_t>)
        for (std::size_t i = 0; auto& pop : r.patch->ions)
        {
            amr::ChunkCountsResource<Particles_t> counts{
                std::addressof(r.patch->particles(core::ParticleArray::domain, i++))};
            fn(pop.name() + "_domain_counts", counts);
        }
}

// fn(level data) for a restart: a view of RestartPatches where the domain arrays' slots hold no
//  cell, else ld itself
template<std::size_t dim, typename PatchData>
void with_restart_data(damn::amr::LevelData<dim, PatchData>& ld, auto&& fn)
{
    using Patch = std::decay_t<decltype(*std::declval<PatchData&>())>;
    if constexpr (requires { typename Patch::Particles_t; })
        if constexpr (core::SlotCelledParticles_c<typename Patch::Particles_t>)
        {
            damn::amr::LevelData<dim, RestartPatch<Patch>> view{ld.level, ld.patches, {}, {}};
            view.data.reserve(ld.data.size());
            for (auto& patch : ld.data)
                view.data.push_back({patch.get()});
            if (ld.prototype)
                view.prototype = std::make_shared<RestartPatch<Patch>>(ld.prototype->get());
            fn(view);
            return;
        }
    fn(ld);
}

} // namespace plamn::models

#endif // PLAMN_MODELS_HYBRID_RESOURCES_HPP
