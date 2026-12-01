#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_TILED_MOVER_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_TILED_MOVER_HPP

// ParallelParticlesSynchronisedMover: a level's tiled patches on damn's pools:
//  doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md

#include "plamn/core/data/field/field_tiles.hpp"
#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/data/particles/exporting/particles_exporting.hpp"
#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/particle_components.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/errors.hpp"
#include "plamn/core/numerics/boundary_condition/boundary_condition.hpp"
#include "plamn/core/numerics/interpolator/interpolating.hpp"
#include "plamn/core/numerics/interpolator/interpolator.hpp"
#include "plamn/core/numerics/moments/moments.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/movers/def_movers.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/particles_moving.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"
#include "plamn/core/numerics/pusher/boris.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/geometry/range.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/operators.hpp"

#include "mkn/gpu.hpp"
#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core
{

/**
 * @brief ParallelParticlesSynchronisedMover moves/deposits ions across every patch of a level in
 * parallel, given a ModelAccessor rather than direct ions/electromag references.
 */
template<typename Particles_t, typename Layout>
class ParallelParticlesSynchronisedMover
{
    static constexpr auto dimension    = Layout::dimension;
    static constexpr auto interp_order = Layout::options.interp_order;
    using Interpolator_t               = Interpolator<dimension, interp_order, /*atomic=*/false>;
    using Interpolating_t              = Interpolating<dimension, interp_order, /*atomic=*/false>;

public:
    using Boxing_t = UpdaterSelectionBoxing<Layout>;

    MoveSpec constexpr static all_spec{}; // push and sync, the domain deposit after the exchange

    void updatePopulations(auto& accessor, PatchBoxings auto const& boxings, double const& dt,
                           UpdaterMode mode = UpdaterMode::all);

    template<MoveSpec spec, DepositSpec deposit_spec = DepositSpec{}>
    void update(auto& accessor, PatchBoxings auto const& boxings, double const& dt);

    // mode all moves only: the domain deposit, after the exchange (deposit_domain)
    static void depositDomain(auto& ions, auto const& layout)
    {
        deposit_domain<dimension, interp_order>(ions, layout);
    }

    void reset() {}

protected:
    // per patch steps, shared with mkn_xyz::ParallelParticlesSynchronisedMover (different dispatch)
    static void reset_moments(auto& accessor);
    template<MoveSpec spec>
    static void post_move_sync(auto& accessor, auto const& boxings, std::size_t const i);
    static void deposit(auto& accessor, auto const& boxings, std::size_t const i);

    double dt_ = 0;

private:
    void updateAndDepositDomain_(auto& accessor, PatchBoxings auto const& boxings);
    void move_(auto& accessor, PatchBoxings auto const& boxings);
    template<MoveSpec spec>
    static void sync_(auto& accessor, PatchBoxings auto const& boxings);
    static void deposit_all_(auto& accessor, PatchBoxings auto const& boxings);

    static auto n_tiles_(auto& view)
    {
        auto& ions = std::get<0>(view.args);
        return ions.size() ? tile_count(ions[0].particleDensity()) : std::size_t{0};
    }

    template<MoveSpec spec>
    static void post_move_sync_(auto& view, auto const& boxings);
    static void deposit_tile_(auto& view, std::size_t const t);
};


template<typename Particles_t, typename Layout>
void ParallelParticlesSynchronisedMover<Particles_t, Layout>::reset_moments(auto& accessor)
{
    if constexpr (not is_tiled(Particles_t::layout_mode))
        for (std::size_t i = 0; i < accessor.size(); ++i)
        {
            auto view      = accessor[i];
            auto [ions, _] = view.args;
            resetMoments(ions);
        }
    else
        damn::core::ThreadPool::INSTANCE().tile_exec(
            accessor.size(), [&](auto const i) { return accessor[i]; },
            [](auto& view) { return n_tiles_(view); },
            [](auto& view, auto const t) { resetMoments(std::get<0>(view.args), t); });
}


template<typename Particles_t, typename Layout>
template<MoveSpec spec>
void ParallelParticlesSynchronisedMover<Particles_t, Layout>::post_move_sync_(auto& view,
                                                                              auto const& boxings)
{
    auto& [ions, _]           = view.args;
    auto const& patch_boxings = boxings.at(view.patchID());

    for (auto& pop : ions)
    {
        core::post_push_sync<spec>(pop.domainParticles(), pop.patchGhostParticles(),
                                   pop.levelGhostParticles(), patch_boxings);
        if constexpr (Particles_t::layout_mode == LayoutMode::SoAChunked)
        { // offsets stale after the push and the sync
            pop.domainParticles().template on_moved<ParticleType::Domain>();
            pop.patchGhostParticles().template on_moved<ParticleType::PatchGhost>();
            pop.levelGhostParticles().template on_moved<ParticleType::LevelGhost>();
        }
    }
}

template<typename Particles_t, typename Layout>
template<MoveSpec spec>
void ParallelParticlesSynchronisedMover<Particles_t, Layout>::post_move_sync(auto& accessor,
                                                                             auto const& boxings,
                                                                             std::size_t const i)
{
    auto view = accessor[i];
    post_move_sync_<spec>(view, boxings);
}


// only writes the moments of tile t, domain and patch ghosts of a tile in the same task
template<typename Particles_t, typename Layout>
void ParallelParticlesSynchronisedMover<Particles_t, Layout>::deposit_tile_(auto& view,
                                                                            std::size_t const t)
{
    Interpolating_t interp;
    for (auto& pop : std::get<0>(view.args))
    {
        interp.particleToMesh_tile(t, pop.domainParticles(), pop.particleDensity(), pop.flux());
        interp.particleToMesh_tile(t, pop.patchGhostParticles(), pop.particleDensity(), pop.flux());
    }
}

template<typename Particles_t, typename Layout>
void ParallelParticlesSynchronisedMover<Particles_t, Layout>::deposit(auto& accessor,
                                                                      auto const& boxings,
                                                                      std::size_t const i)
{
    auto view            = accessor[i];
    auto [ions, _]       = view.args;
    auto const patch_id  = view.patchID();
    auto const& boxing_i = boxings.at(patch_id);
    Interpolating_t interp;
    for (auto& pop : ions)
    {
        interp.particleToMesh(pop.domainParticles(), boxing_i.layout, pop.particleDensity(),
                              pop.flux());
        interp.particleToMesh(pop.patchGhostParticles(), boxing_i.layout, pop.particleDensity(),
                              pop.flux());
    }
}


template<typename Particles_t, typename Layout>
void ParallelParticlesSynchronisedMover<Particles_t, Layout>::updatePopulations(
    auto& accessor, PatchBoxings auto const& boxings, double const& dt, UpdaterMode mode)
{
    if (mode == UpdaterMode::domain_only)
        update<copy_spec>(accessor, boxings, dt);
    else
        update<all_spec>(accessor, boxings, dt);
}

template<typename Particles_t, typename Layout>
template<MoveSpec spec, DepositSpec deposit_spec>
void ParallelParticlesSynchronisedMover<Particles_t, Layout>::update(
    auto& accessor, PatchBoxings auto const& boxings, double const& dt)
{
    check_move_spec<spec>();
    DAMN_LOG_SCOPE(2, "ParticlesSynchronisedMover::updatePopulations");

    dt_ = dt;
    if constexpr (spec.copy)
    {
        reset_moments(accessor);
        updateAndDepositDomain_(accessor, boxings);
    }
    else
    {
        if (accessor.size() == 0)
            return;
        DAMN_LOG_SCOPE(1, "ParticlesSynchronisedMover::updateAll_");
        move_(accessor, boxings);
        if constexpr (spec.sync)
            sync_<spec>(accessor, boxings);
        if constexpr (spec.deposit)
            deposit_all_(accessor, boxings);
    }
}


template<typename Particles_t, typename Layout>
void ParallelParticlesSynchronisedMover<Particles_t, Layout>::updateAndDepositDomain_(
    auto& accessor, PatchBoxings auto const& boxings)
{
    DAMN_LOG_SCOPE(1, "ParticlesSynchronisedMover::updateAndDepositDomain_");

    if (accessor.size() == 0)
        return;

    using Accessor_t = std::remove_reference_t<decltype(accessor)>;
    MultiBoris<Accessor_t, Interpolator_t>{dt_, accessor}.template move<MultiBorisMode::COPY>(
        boxings);
}


template<typename Particles_t, typename Layout>
void ParallelParticlesSynchronisedMover<Particles_t, Layout>::move_(
    auto& accessor, PatchBoxings auto const& boxings)
{
    using Accessor_t = std::remove_reference_t<decltype(accessor)>;
    DAMN_LOG_SCOPE(1, "ParticlesSynchronisedMover::updateAll_::multi_boris");
    MultiBoris<Accessor_t, Interpolator_t>{dt_, accessor}.move(boxings);
}


// the moments of every patch, reset first, from its domain and patch ghost particles (tiled: a
//  task per tile)
template<typename Particles_t, typename Layout>
void ParallelParticlesSynchronisedMover<Particles_t, Layout>::deposit_all_(
    auto& accessor, PatchBoxings auto const& boxings)
{
    DAMN_LOG_SCOPE(1, "ParticlesSynchronisedMover::updateAll_::deposit");
    reset_moments(accessor);
    auto& tp = damn::core::ThreadPool::INSTANCE();
    if constexpr (is_tiled(Particles_t::layout_mode))
        tp.tile_exec(
            accessor.size(), [&](auto const i) { return accessor[i]; },
            [](auto& view) { return n_tiles_(view); },
            [](auto& view, auto const t) { deposit_tile_(view, t); });
    else
        for (std::size_t i = 0; i < accessor.size(); ++i)
            deposit(accessor, boxings, i);
}


template<typename Particles_t, typename Layout>
template<MoveSpec spec>
void ParallelParticlesSynchronisedMover<Particles_t, Layout>::sync_(
    auto& accessor, PatchBoxings auto const& boxings)
{
    // AoSCMTS: only writes tile t of each population's arrays
    auto const post_move_sync_tile = [&](auto& view, auto const t) {
        auto const& patch_boxings = boxings.at(view.patchID());
        for (auto& pop : std::get<0>(view.args))
            core::post_move_sync_tile(pop.domainParticles(), pop.patchGhostParticles(),
                                      pop.levelGhostParticles(), patch_boxings, t);
    };
    auto const post_move_sync_finalize = [](auto& view) {
        for (auto& pop : std::get<0>(view.args))
            core::post_move_sync_finalize(pop.domainParticles(), pop.patchGhostParticles(),
                                          pop.levelGhostParticles());
    };

    {
        auto& tp = damn::core::ThreadPool::INSTANCE();
        {
            DAMN_LOG_SCOPE(1, "ParticlesSynchronisedMover::updateAll_::post_move_sync");
            if constexpr (Particles_t::layout_mode == LayoutMode::AoSCMTS)
            {
                tp.tile_exec(
                    accessor.size(), [&](auto const i) { return accessor[i]; },
                    [](auto& view) { return n_tiles_(view); }, post_move_sync_tile);
                tp.patch_exec(
                    accessor.size(), [&](auto const i) { return accessor[i]; },
                    post_move_sync_finalize);
            }
            else
                tp.patch_exec( // moves particles between tiles
                    accessor.size(), [&](auto const i) { return accessor[i]; },
                    [&](auto& view) { post_move_sync_<spec>(view, boxings); });
        }
    }
}

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_TILED_MOVER_HPP
