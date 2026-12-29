#ifndef PLAMN_MODELS_HYBRID_RESOURCES_HPP
#define PLAMN_MODELS_HYBRID_RESOURCES_HPP

// a hybrid patch's resources as damn's schedules see them, by name, in a fixed order: the same on
//  every patch of the model (grid_table): doc/models/hybrid/patch.md

#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn/core/data/particles/particle_iteration.hpp"
#include "plamn/core/data/particles/particles_layout.hpp"

#include "plamn/amr/resources.hpp"
#include "plamn/amr/untiled.hpp"

#include "plamn/models/hybrid/patch.hpp"
#include "plamn/models/hybrid/sets.hpp"

#include "damn/amr/level_data.hpp"
#include "damn/core/geometry/box_spans.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::models::detail
{
std::array<char const*, 3> constexpr inline xyz{"_x", "_y", "_z"};

void vector_grids(std::string const& name, auto& grids, auto&& fn)
{
    for (std::size_t i = 0; i < 3; ++i)
        fn(name + xyz[i], grids[i]);
}

// a resource over flat of resource's ghost width
template<typename Flat, typename Particles, std::uint32_t gw>
auto flat_resource(amr::ParticleResource<Particles, gw> const&, Flat& flat)
{
    return amr::particle_resource<gw>(flat);
}

// src's chunks of the cells of box into dst's, whole, column by column: their sizes
//  expected, room reserved once, the chunks taken (a range each, not particle by particle)
void take_chunks(auto& dst, auto const& src, auto const& box)
{
    auto const cells = box * src.shell();
    if (!cells)
        return;
    damn::core::for_each_point(*cells, [&](auto const& cell) {
        if (auto const k = src.chunk_size(cell))
            dst.expect_arrivals(cell, k);
    });
    dst.reserve_arrivals();
    damn::core::for_each_point(*cells, [&](auto const& cell) { dst.take_chunk(src, cell); });
}
} // namespace plamn::models::detail


namespace plamn::models
{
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
    fn("ions_charge_density_old", patch.oldChargeDensity);
    detail::vector_grids("ions_charge_flux_old", patch.oldChargeFlux, fn);

    fn("Pe", *patch.electronPressure);
    patch.for_each_electron_grid(fn);

    for (std::size_t i = 0; auto& ion_pop : patch.ions)
    {
        auto const& name = ion_pop.name();
        auto& pop        = patch.populations[i++];
        fn(name + "_density", pop->density);
        fn(name + "_charge_density", pop->charge_density);
        detail::vector_grids(name + "_flux", pop->flux, fn);
    }
    if (patch.over_mhd) // last: the other patches' indices unchanged (one level's only)
        for (std::size_t i = 0; i < patch.over_mhd->size(); ++i)
            fn(hybrid::mhd_prim_names[i], (*patch.over_mhd)[i]);
    if (patch.to_mhd)
        for (std::size_t i = 0; i < patch.to_mhd->size(); ++i)
            fn(hybrid::mhd_sync_names[i], (*patch.to_mhd)[i]);
    if (patch.reflux_sums)
        for (std::size_t d = 0; d < patch.reflux_sums->size(); ++d)
            for (std::size_t i = 0; auto const& name : hybrid::mhd_reflux_names(d))
                fn(name, (*patch.reflux_sums)[d][i++]);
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

// a patch of chunked tiles as a restart reads and writes it: each population's domain one sorted
//  array over the patch (a tile's array type), its column ranges exported from the tiles' own
//  cells before writing, the tiles' taken back after reading. The tiles are not stored: their
//  size free to change across restarts
template<typename Patch>
struct FlatParticlesPatch
{
    using Tiles_t = Patch::Particles_t;
    using Flat_t  = Tiles_t::inner_vector_t;

    Patch* patch;
    std::vector<Flat_t> domains; // per population
};

// fn(name, resource) as the patch's, each domain's tiles its flat array, its counts after; the
//  other particle arrays (not stored) left out
template<typename Patch>
void for_each_resource(FlatParticlesPatch<Patch>& r, auto&& fn)
{
    using Flat_t = FlatParticlesPatch<Patch>::Flat_t;
    for_each_resource(*r.patch, [&](auto const& name, auto& resource) {
        for (std::size_t i = 0; i < r.domains.size(); ++i)
            if constexpr (requires { resource.particles; })
                if (static_cast<void const*>(resource.particles)
                    == std::addressof(r.patch->particles(core::ParticleArray::domain, i)))
                {
                    auto flat = detail::flat_resource(resource, r.domains[i]);
                    amr::ChunkCountsResource<Flat_t> counts{&r.domains[i]};
                    fn(name, flat);
                    fn(name + "_counts", counts);
                    return;
                }
        if constexpr (!requires { resource.particles; }) // the other arrays not stored
            fn(name, resource);
    });
}

enum class RestartIO : std::uint8_t { write, read };
} // namespace plamn::models


namespace plamn::models::detail
{
template<typename PatchData>
using patch_of_t = std::decay_t<decltype(*std::declval<PatchData&>())>;
} // namespace plamn::models::detail


namespace plamn::models
{
// a level's patches' particles: tiles
template<typename PatchData>
concept TiledData = requires { typename detail::patch_of_t<PatchData>::Particles_t; }
                    and core::is_tiled(detail::patch_of_t<PatchData>::Particles_t::layout_mode);
// tiles of chunked arrays
template<typename PatchData>
concept ChunkedTilesData
    = requires { typename detail::patch_of_t<PatchData>::Particles_t; }
      and core::is_tiled(detail::patch_of_t<PatchData>::Particles_t::layout_mode)
      and core::is_chunked(detail::patch_of_t<PatchData>::Particles_t::layout_mode);
// one array each whose slots hold no cell
template<typename PatchData>
concept SlotCelledData = requires {
    typename detail::patch_of_t<PatchData>::Particles_t;
} and core::SlotCelledParticles_c<typename detail::patch_of_t<PatchData>::Particles_t>;

// fn(level data) for a restart, chunked tiles: a view of FlatParticlesPatches, the domains'
//  chunks taken from the tiles before writing (io write), back to the tiles after reading
template<std::size_t dim, typename PatchData>
    requires ChunkedTilesData<PatchData>
void with_restart_data(damn::amr::LevelData<dim, PatchData>& ld, RestartIO const io, auto&& fn)
{
    using Patch     = detail::patch_of_t<PatchData>;
    using View_t    = FlatParticlesPatch<Patch>;
    using Flat_t    = View_t::Flat_t;
    auto const make = [&](Patch& patch) {
        View_t v{std::addressof(patch), {}};
        for (std::size_t i = 0; i < patch.ions.size(); ++i)
        {
            auto& tiles = patch.particles(core::ParticleArray::domain, i);
            auto& flat  = v.domains.emplace_back(Flat_t{tiles.box()});
            if (io == RestartIO::write)
                for (std::size_t t = 0; t < tiles().size(); ++t)
                    detail::take_chunks(flat, tiles()[t](), tiles.core_(t));
        }
        return v;
    };
    damn::amr::LevelData<dim, View_t> view{ld.level, ld.patches, {}, {}};
    view.data.reserve(ld.data.size());
    for (auto& patch : ld.data)
        view.data.push_back(make(*patch));
    if (ld.prototype)
        view.prototype = std::make_shared<View_t>(make(*ld.prototype->get()));
    fn(view);
    if (io == RestartIO::write)
        return;
    for (auto& v : view.data)
        for (std::size_t i = 0; i < v.domains.size(); ++i)
        {
            auto& flat  = v.domains[i];
            auto& tiles = v.patch->particles(core::ParticleArray::domain, i);
            flat.adopt_counts();
            for (std::size_t t = 0; t < tiles().size(); ++t)
                detail::take_chunks(tiles()[t](), flat, tiles.core_(t));
            tiles.on_appended(); // counted
        }
}

// a view of RestartPatches: the domain arrays' cells as counts
template<std::size_t dim, typename PatchData>
    requires SlotCelledData<PatchData>
void with_restart_data(damn::amr::LevelData<dim, PatchData>& ld, RestartIO const /*io*/, auto&& fn)
{
    using Patch = detail::patch_of_t<PatchData>;
    damn::amr::LevelData<dim, RestartPatch<Patch>> view{ld.level, ld.patches, {}, {}};
    view.data.reserve(ld.data.size());
    for (auto& patch : ld.data)
        view.data.push_back({patch.get()});
    if (ld.prototype)
        view.prototype = std::make_shared<RestartPatch<Patch>>(ld.prototype->get());
    fn(view);
}

// tiles of other arrays (AoS tiles): not yet
template<std::size_t dim, typename PatchData>
    requires(TiledData<PatchData> and !ChunkedTilesData<PatchData>)
void with_restart_data(damn::amr::LevelData<dim, PatchData>& /*ld*/, RestartIO const /*io*/,
                       auto&& /*fn*/)
{
    throw std::runtime_error("plamn restarts: tiled particle layouts but SoAChunkedWinTS not yet");
}

// ld itself
template<std::size_t dim, typename PatchData>
    requires(!TiledData<PatchData> and !SlotCelledData<PatchData>)
void with_restart_data(damn::amr::LevelData<dim, PatchData>& ld, RestartIO const /*io*/, auto&& fn)
{
    fn(ld);
}
} // namespace plamn::models

#endif // PLAMN_MODELS_HYBRID_RESOURCES_HPP
