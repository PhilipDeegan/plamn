#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_TILED_MOVER_MKN_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_TILED_MOVER_MKN_HPP

// mkn_xyz::ParallelParticlesSynchronisedMover: unified memory, mkn.gpu streams:
//  doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md

#include "plamn/core/data/field/field_tiles.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/numerics/interpolator/interpolating.hpp"
#include "plamn/core/numerics/interpolator/interpolator.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/movers/def_movers.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/movers/tiled_mover.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/particles_moving.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"

#include "damn/core/exec/kernels.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"

#include "mkn/gpu.hpp"
#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

namespace plamn::core::mkn_xyz
{

/**
 * @brief mkn_xyz::ParallelParticlesSynchronisedMover: core::ParallelParticlesSynchronisedMover
 * steps dispatched with mkn.gpu ThreadedStreamLauncher (one host thread + stream per patch), and
 * GPU deposit kernels
 */
template<typename Particles_t, typename Layout>
class ParallelParticlesSynchronisedMover
    : public core::ParallelParticlesSynchronisedMover<Particles_t, Layout>
{
    using Super = core::ParallelParticlesSynchronisedMover<Particles_t, Layout>;

    static constexpr auto dimension    = Layout::dimension;
    static constexpr auto interp_order = Layout::options.interp_order;
    static constexpr bool atomic_interp
        = Particles_t::alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
    using Interpolator_t  = Interpolator<InterpolatorSpec{
        .dimension = dimension, .interp_order = interp_order, .atomic = atomic_interp}>;
    using Interpolating_t = Interpolating<dimension, interp_order, atomic_interp>;

public:
    using Boxing_t = Super::Boxing_t;

    // tiles of particles over untiled fields (SoAChunkedWinTS): its backend syncs the level's
    //  tiles at once (sync_level_on_device) and settles them after the deposit (settle_patch)
    static constexpr bool windows = Particles_t::layout_mode == LayoutMode::SoAChunkedWinTS;

    // damn's synchronous pools (DAMN_THREAD_POOL_SYNC): the host steps on this thread too
    auto constexpr static synchronous = damn::core::ThreadPool::synchronous;

    // push, sync and deposit on the device
    MoveSpec constexpr static all_spec{.deposit = true};

    void updatePopulations(auto& accessor, PatchBoxings auto const& boxings, double const& dt,
                           UpdaterMode mode = UpdaterMode::all);

    template<MoveSpec spec, DepositSpec deposit_spec = DepositSpec{}>
    void update(auto& accessor, PatchBoxings auto const& boxings, double const& dt);

    // after a deposit of the caller's (an update without its own, its sync left crossers in
    //  their source tiles' halos): each tile's halo to its owners (SoAChunkedWinTS); an update
    //  that deposits settles after its deposit
    template<typename Accessor>
    static constexpr bool settles = windows;

    static void settle(auto& accessor)
        requires(windows);
    // settle(accessor) as a callable, to run on another thread
    static auto settler(auto const& accessor)
        requires(windows)
    {
        return [accessor]() mutable { settle(accessor); };
    }

private:
    void updateAndDepositDomain_(auto& accessor, PatchBoxings auto const& boxings);
    template<MoveSpec spec, DepositSpec deposit_spec = DepositSpec{}>
    void updateAndDepositAll_(auto& accessor, PatchBoxings auto const& boxings);

    // untiled fields in GPU_UNIFIED: moments zeroed on each patch's stream, ahead of its push /
    //  deposit
    static constexpr bool moments_on_streams
        = Particles_t::alloc_mode == damn::AllocatorMode::GPU_UNIFIED
          and not tiles_fields(Particles_t::layout_mode);

    void reset_moments_(auto& accessor, auto& in);
};


template<typename Particles_t, typename Layout>
void ParallelParticlesSynchronisedMover<Particles_t, Layout>::reset_moments_(auto& accessor,
                                                                             auto& in)
{
    if constexpr (moments_on_streams)
    {
        auto zero = [&](auto const i) mutable {
            auto view      = accessor[i];
            auto [ions, _] = view.args;
            auto& stream   = in.streamer.streams[i];
            for (auto& pop : ions)
            {
                auto& density = pop.particleDensity();
                damn::core::gpu::zero_async(density.data(), density.size(), stream);
                for (auto& component : pop.flux())
                    damn::core::gpu::zero_async(component.data(), component.size(), stream);
            }
        };

        if constexpr (synchronous)
            for (std::size_t i = 0; i < accessor.size(); ++i)
                zero(i);
        else
            in.streamer.host(std::move(zero));
    }
}


template<typename Particles_t, typename Layout>
void ParallelParticlesSynchronisedMover<Particles_t, Layout>::settle(auto& accessor)
    requires(windows)
{
    DAMN_LOG_SCOPE(2, "mkn_xyz::ParticlesSynchronisedMover::settle");
    using Accessor_t = std::remove_reference_t<decltype(accessor)>;
    DAMN_WITH_MKN_GPU(mkn::gpu::sync()); // the caller's deposits, on any stream, read the halos
    for (std::size_t i = 0; i < accessor.size(); ++i)
    {
        auto view = accessor[i];
        MultiBoris<Accessor_t, Interpolator_t>::Backend::settle_patch(view);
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
    DAMN_LOG_SCOPE(2, "mkn_xyz::ParticlesSynchronisedMover::updatePopulations");

    if constexpr (not moments_on_streams) // else zeroed on each patch's stream
        Super::reset_moments(accessor);
    this->dt_ = dt;
    if constexpr (spec.copy)
        updateAndDepositDomain_(accessor, boxings);
    else
        updateAndDepositAll_<spec, deposit_spec>(accessor, boxings);
}


template<typename Particles_t, typename Layout>
void ParallelParticlesSynchronisedMover<Particles_t, Layout>::updateAndDepositDomain_(
    auto& accessor, PatchBoxings auto const& boxings)
{
    DAMN_LOG_SCOPE(1, "mkn_xyz::ParticlesSynchronisedMover::updateAndDepositDomain_");

    if (accessor.size() == 0)
        return;

    using Accessor_t = std::remove_reference_t<decltype(accessor)>;
    MultiBoris<Accessor_t, Interpolator_t> in{this->dt_, accessor};
    reset_moments_(accessor, in);
    in.template move<MultiBorisMode::COPY>(boxings);

    if constexpr (not synchronous)
    {
        in.streamer.join();
        in.streamer.dump_times(detail::timings_dir_str + "/updateAndDepositDomain.txt");
    }
}


template<typename Particles_t, typename Layout>
template<MoveSpec spec, DepositSpec deposit_spec>
void ParallelParticlesSynchronisedMover<Particles_t, Layout>::updateAndDepositAll_(
    auto& accessor, PatchBoxings auto const& boxings)
{
    DAMN_LOG_SCOPE(1, "mkn_xyz::ParticlesSynchronisedMover::updateAndDepositAll_");

    if (accessor.size() == 0)
        return;

    using Accessor_t = std::remove_reference_t<decltype(accessor)>;
    using Tile_vt    = Accessor_t::Model_t::electromag_type::vecfield_type::field_type::value_type;

    MultiBoris<Accessor_t, Interpolator_t> in{this->dt_, accessor};
    reset_moments_(accessor, in);
    in.move(boxings);

    if constexpr (spec.sync and windows)
    { // the level's at once, after every patch's push (MultiBoris' sync step waits on its stream)
        auto const sync_level = [&]() {
            MultiBoris<Accessor_t, Interpolator_t>::Backend::template sync_level_on_device<spec>(
                accessor, boxings);
        };
        if constexpr (synchronous)
            sync_level();
        else
        { // every patch at the barrier, one runs it, the others wait at the next
            in.streamer.barrier();
            in.streamer.host_group_idx(accessor.size(), 0,
                                       [=](auto const /*i*/) mutable { sync_level(); });
            in.streamer.barrier();
        }
    }
    else if constexpr (spec.sync)
    {
        auto post_move_sync = [&](auto const i) mutable {
            Super::template post_move_sync<spec>(accessor, boxings, i);
        };

        if constexpr (synchronous)
            for (std::size_t i = 0; i < accessor.size(); ++i)
                post_move_sync(i);
        else
            in.streamer.host(std::move(post_move_sync));
    }
    else
        unsort_unsynced<Particles_t>(accessor);

    if constexpr (not spec.deposit)
    {
        // the push (and sync) alone: nothing deposited
    }
    else if constexpr (Particles_t::alloc_mode == damn::AllocatorMode::GPU_UNIFIED
                       and tiles_fields(Particles_t::layout_mode))
    {
        auto deposit = [&](auto const i) mutable {
            auto view      = accessor[i];
            auto [ions, _] = view.args;
            for (std::size_t j = 0; j < ions.size(); ++j)
            {
                auto& pop = ions[j];

                if constexpr (Particles_t::layout_mode == LayoutMode::AoSPCTS)
                {
                    // block = (tile, cell), threads stride the cell (on_tile_cells)
                    auto const deposit_tiles = [&](auto& particles) {
                        using Launcher       = damn::core::gpu::TileCellLauncher<false>;
                        auto const parts     = *particles;
                        auto const max_cells = Launcher::max_cells(parts);
                        if (max_cells == 0)
                            return;

                        std::size_t const threads = damn::kernel::warp_size();
                        auto pdensity = untiled_view(pop.particleDensity()); // plain views
                        auto flux     = untiled_view(pop.flux());
                        Launcher{parts().size(), max_cells, threads}.stream(
                            in.streamer.streams[i], [=] __device__() mutable {
                                Interpolating_t::template on_tile_cells<Tile_vt, Launcher>(
                                    parts, flux, pdensity, threads);
                            });
                    };
                    deposit_tiles(pop.domainParticles());
                    deposit_tiles(pop.patchGhostParticles());
                }
                else
                {
                    // largest tile field, incl. ghosts
                    auto const n_points = pop.particleDensity().max_tile_size();
                    auto const domain   = *pop.domainParticles();
                    auto pdensity       = untiled_view(pop.particleDensity()); // plain views
                    auto flux           = untiled_view(pop.flux());
                    auto const mode     = tile_deposit_mode(
                        n_points, 0, damn::core::gpu::max_dynamic_shared_bytes());
                    with_tile_deposit(mode, [&](auto deposit_c) {
                        using Launcher = damn::core::gpu::ChunkLauncher<false>;
                        Launcher launcher{1, 0};
                        launcher.b.x = damn::kernel::warp_size() * deposit_spec.warps;
                        launcher.g.x = domain().size();
                        launcher.ds  = tile_deposit_bytes(deposit_c(), n_points);
                        launcher.stream(in.streamer.streams[i], [=] __device__() mutable {
                            Interpolating_t::template on_tiles<Tile_vt, decltype(deposit_c)::value,
                                                               deposit_spec.warps>(domain, flux,
                                                                                   pdensity);
                        });
                    });
                }
            }
        };

        if constexpr (synchronous)
            for (std::size_t i = 0; i < accessor.size(); ++i)
                deposit(i);
        else
            in.streamer.host(std::move(deposit));
    }
    else
    {
        auto deposit = [&](auto const i) mutable {
            if constexpr (Particles_t::alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
            { // untiled: this updater's atomic interpolating, a device kernel per array
                auto view            = accessor[i];
                auto [ions, _]       = view.args;
                auto const& boxing_i = boxings.at(view.patchID());
                auto& stream         = in.streamer.streams[i];
                Interpolating_t interp;
                for (auto& pop : ions)
                {
                    auto const deposit_all = [&](auto& particles) {
                        if constexpr (windows) // each tile's array, its halo too: where they are
                            for (auto& tile : particles())
                                interp.particleToMesh(tile(), boxing_i.layout,
                                                      pop.particleDensity(), pop.flux(), 1.,
                                                      stream);
                        else
                            interp.particleToMesh(particles, boxing_i.layout, pop.particleDensity(),
                                                  pop.flux(), 1., stream);
                    };
                    deposit_all(pop.domainParticles());
                    deposit_all(pop.patchGhostParticles());
                }
                if constexpr (windows)
                { // the deposits done (they read the halos): each tile's halo to its owners
                    stream.sync();
                    MultiBoris<Accessor_t, Interpolator_t>::Backend::settle_patch(view);
                }
            }
            else
                Super::deposit(accessor, boxings, i);
        };

        if constexpr (synchronous)
            for (std::size_t i = 0; i < accessor.size(); ++i)
                deposit(i);
        else
            in.streamer.host(std::move(deposit));
    }

    if constexpr (not synchronous)
    {
        in.streamer.join();
        in.streamer.dump_times(detail::timings_dir_str + "/updateAndDepositAll.txt");
    }


#if DAMN_DEBUG
    for (std::size_t i = 0; i < accessor.size(); ++i)
    {
        auto view                 = accessor[i];
        auto [ions, _]            = view.args;
        auto const patch_id       = view.patchID();
        auto const& patch_boxings = boxings.at(patch_id);

        for (std::size_t j = 0; j < ions.size(); ++j)
        {
            auto& pop = ions[j];
            particles_domain_is_valid(pop.domainParticles(), patch_boxings.domainBox);
            particles_ghost_is_valid(pop.patchGhostParticles(), patch_boxings.domainBox,
                                     patch_boxings.ghostBox);
            particles_ghost_is_valid(pop.levelGhostParticles(), patch_boxings.domainBox,
                                     patch_boxings.ghostBox);
        }
    }
#endif /* DAMN_DEBUG */
}

} // namespace plamn::core::mkn_xyz

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_TILED_MOVER_MKN_HPP
