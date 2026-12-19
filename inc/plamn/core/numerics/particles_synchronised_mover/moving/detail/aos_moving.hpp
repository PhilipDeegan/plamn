#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_AOS_MOVING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_AOS_MOVING_HPP

// MultiBorisBackend<AoS>: untiled, a patch at a time, a host loop or a thread per particle:
//  doc/core/numerics/particles_synchronised_mover/moving/particles_moving.md

#include "plamn/core/data/field/field_tiles.hpp"
#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/data/particles/storage/soa.hpp"
#include "plamn/core/numerics/interpolator/interpolator.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/def_moving.hpp"
#include "plamn/core/numerics/pusher/boris.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"

#if defined(MKN_WITH_MKN_AVX) // the AoS4SoAChunked staging
#include "plamn/core/data/particles/aos_transpose.hpp"
#endif

#include <cstdlib>
#include <tuple>
#include <type_traits>

namespace plamn::core
{
template<LayoutMode layout, typename ModelAccessor, typename Interpolator>
struct MultiBorisBackend;

template<typename ModelAccessor, typename Interpolator>
struct MultiBorisBackend<LayoutMode::AoS, ModelAccessor, Interpolator>
{
    using MultiBoris_t   = MultiBoris<ModelAccessor, Interpolator>;
    using Layout_t       = MultiBoris_t::Layout_t;
    using Particles_t    = MultiBoris_t::Particles_t;
    using Interpolator_t = Interpolator;

    static constexpr auto dim        = Layout_t::dimension;
    static constexpr auto alloc_mode = Particles_t::alloc_mode;

    // mkn_xyz::MultiBoris dispatch: untiled, untracked (leavers partitioned after,
    //  post_move_sync), GPU_UNIFIED SoA pushes (REF) and pushes copies + deposits (COPY) on the
    //  device, a thread per particle, global atomics
    static constexpr bool flat = true;
    static constexpr bool has_gpu_copy
        = alloc_mode == damn::AllocatorMode::GPU_UNIFIED and is_soa(Particles_t::layout_mode);

    static void prepare_gpu_copy(auto& in, auto const& boxings)
    {
        prepare_gpu_copy_boxes(in, boxings);
    }

    template<MultiBorisMode mode>
    static void move_gpu_copy(auto& in, auto const i);

    template<MultiBorisMode mode>
    static void move_cpu_copy(auto& in, auto const& boxings, auto const i)
    {
        auto view = in.accessor[i];
        move_patch<mode>(in, view, boxings);
    }

    template<MultiBorisMode mode>
    static void move_rest(auto& in, auto const& boxings, auto const i);

    static void sync_ref(auto& /*view*/, auto& /*stream*/) {}

    // one particle, host or device: false if a level ghost left the ghost box on the first
    //  half step (it is then not accelerated)
    template<auto type>
    static bool push_particle(auto& particle, auto const& em, auto const& layout,
                              auto const& ghostBox, auto const& halfdt,
                              double const coef1) DAMN_ALL;

    template<MultiBorisMode mode>
    static void move_pooled(MultiBoris_t& in, auto const& boxings);

    template<MultiBorisMode mode>
    static void move_patch(MultiBoris_t& in, auto& view, auto const& boxings);

    template<auto type>
    static bool push(auto& particle, auto&&... args);

    template<auto type>
    static void push_all(auto& particles, auto&&... args);

    template<auto type>
    static void push_copies_and_deposit(auto const& particles, auto& pop, auto&&... args);

    // fn(particle) for each particle: SoA stores components in columns, so a Particle<dim>
    //  is loaded per index and, if `store`, written back after fn
    template<bool store>
    static void per_particle(auto& particles, auto&& fn)
    {
        if constexpr (is_soa(Particles_t::layout_mode))
            for (std::size_t i = 0; i < particles.size(); ++i)
            {
                if (particles.weight()[i] == 0) // SoAChunked's gaps
                    continue;
                auto particle = particles.copy(i);
                fn(particle);
                if constexpr (store)
                    particles.assign(particle, i);
            }
        else if constexpr (store)
            for (auto& particle : particles)
                fn(particle);
        else
            for (auto particle : particles)
                fn(particle);
    }
};

template<typename ModelAccessor, typename Interpolator>
template<MultiBorisMode mode>
void MultiBorisBackend<LayoutMode::AoS, ModelAccessor, Interpolator>::move_pooled(
    MultiBoris_t& in, auto const& boxings)
{
    damn::core::ThreadPool::INSTANCE().patch_exec(
        in.accessor.size(), [&](auto const i) { return in.accessor[i]; },
        [&](auto& view) { move_patch<mode>(in, view, boxings); });
}


template<typename ModelAccessor, typename Interpolator>
template<MultiBorisMode mode>
void MultiBorisBackend<LayoutMode::AoS, ModelAccessor, Interpolator>::move_patch(
    MultiBoris_t& in, auto& view, auto const& boxings)
{
    DAMN_LOG_SCOPE(3, "MultiBoris::flat::move_patch");

    auto [ions, em]    = view.args;
    auto const& layout = view.layout;
    auto const& boxing = boxings.at(view.patchID());
    auto const halfdt  = in.mesh(layout.dx, in.dt);
    Interpolator_t interp;

    for (auto& pop : ions)
    {
        double const coef1 = pop.charge() * (0.5 * in.dt / pop.mass());
        auto const args    = std::forward_as_tuple(em, layout, boxing, halfdt, coef1, interp);

        auto const per_type = [&]<auto type>(auto& particles) {
            std::apply(
                [&](auto&... as) {
                    if constexpr (mode == MultiBorisMode::COPY)
                        push_copies_and_deposit<type>(particles, pop, as...);
                    else
                        push_all<type>(particles, as...);
                },
                args);
        };

        per_type.template operator()<ParticleType::Domain>(pop.domainParticles());
        per_type.template operator()<ParticleType::LevelGhost>(pop.levelGhostParticles());
    }
}


template<typename ModelAccessor, typename Interpolator>
template<auto type>
bool MultiBorisBackend<LayoutMode::AoS, ModelAccessor, Interpolator>::push(auto& particle,
                                                                           auto&&... args)
{
    auto&& [em, layout, boxing, halfdt, coef1, interp] = std::forward_as_tuple(args...);
    return push_particle<type>(particle, em, layout, boxing.ghostBox, halfdt, coef1);
}


template<typename ModelAccessor, typename Interpolator>
template<auto type>
bool MultiBorisBackend<LayoutMode::AoS, ModelAccessor, Interpolator>::push_particle(
    auto& particle, auto const& em, auto const& layout, auto const& ghostBox, auto const& halfdt,
    double const coef1) DAMN_ALL
{
    particle.iCell() = boris::advance<alloc_mode>(particle, halfdt);

    if constexpr (type == ParticleType::LevelGhost)
        if (!isIn(particle.iCell(), ghostBox))
            return false;

    Interpolator_t interp;
    boris::accelerate(particle, interp.m2p(particle, em, layout), coef1);
    particle.iCell() = boris::advance<alloc_mode>(particle, halfdt);
    return true;
}


// REF push of one patch: GPU_UNIFIED SoA on the device, a thread per particle loading it from
//  the columns, pushing and storing it back; else the host loop
template<typename ModelAccessor, typename Interpolator>
template<MultiBorisMode mode>
void MultiBorisBackend<LayoutMode::AoS, ModelAccessor, Interpolator>::move_rest(auto& in,
                                                                                auto const& boxings,
                                                                                auto const i)
{
    DAMN_LOG_SCOPE(3, "MultiBoris::flat::move_rest");

    auto view = in.accessor[i];
    if constexpr (alloc_mode == damn::AllocatorMode::GPU_UNIFIED
                  and is_soa(Particles_t::layout_mode))
    {
#if DAMN_HAVE_MKN_GPU
        auto [ions, em]     = view.args;
        auto const emv      = untiled_view(em); // plain views for the device
        auto const layout   = view.layout;
        auto const ghostBox = boxings.at(view.patchID()).ghostBox;
        auto const halfdt   = in.mesh(layout.dx, in.dt);

        for (auto& pop : ions)
        {
            double const coef1 = pop.charge() * (0.5 * in.dt / pop.mass());
            auto const push    = [&]<auto type>(auto& particles) {
                auto ps = particles.view();
                if (ps.size() == 0)
                    return;
                // a chunked domain with gaps: each slot's move (ChunkMove) for the sync, in its
                //  slots_ (free until the sync's resettle or sort)
                chunk_offset_t* codes = nullptr;
                if constexpr (type == ParticleType::Domain
                              and Particles_t::layout_mode == LayoutMode::SoAChunked)
                    if (particles.has_slack())
                    {
                        particles.slots_.resize(ps.size(), /*copy=*/false);
                        codes = particles.slots_.data();
                    }
                damn::kernel::launch(in.streamer.streams[i], ps.size(), [=] DAMN_ALL() mutable {
                    auto const pi = damn::kernel::idx();
                    auto particle = ps.copy(pi);
                    if (particle.weight() == 0) // a chunk's gap: stays where it is
                    {
                        if (codes)
                            codes[pi] = 0;
                        return;
                    }
                    auto const before = particle.iCell();
                    push_particle<type>(particle, emv, layout, ghostBox, halfdt, coef1);
                    ps.assign(particle, pi);
                    if (codes)
                        codes[pi] = ChunkMove::code<dim>(before, particle.iCell());
                });
            };
            push.template operator()<ParticleType::Domain>(pop.domainParticles());
            push.template operator()<ParticleType::LevelGhost>(pop.levelGhostParticles());
        }
#endif
    }
    else
        move_patch<mode>(in, view, boxings);
}


// COPY of one patch on the device: a thread per particle pushes a copy loaded from the columns,
//  and deposits it (global atomics) if it stays in this patch's deposit boxes, as
//  push_copies_and_deposit: domain particles and level ghosts in the non level ghost boxes
template<typename ModelAccessor, typename Interpolator>
template<MultiBorisMode mode>
void MultiBorisBackend<LayoutMode::AoS, ModelAccessor, Interpolator>::move_gpu_copy(
    [[maybe_unused]] auto& in, [[maybe_unused]] auto const i)
{
    DAMN_LOG_SCOPE(3, "MultiBoris::flat::move_gpu_copy");

#if DAMN_HAVE_MKN_GPU
    static_assert(has_gpu_copy);
    using Deposit_t = core::Interpolator<core::InterpolatorSpec{
        .dimension = dim, .interp_order = Layout_t::options.interp_order, .atomic = true}>;

    auto view           = in.accessor[i];
    auto [ions, em]     = view.args;
    auto const emv      = untiled_view(em); // plain views for the device
    auto const layout   = view.layout;
    auto const halfdt   = in.mesh(layout.dx, in.dt);
    auto const ghostBox = damn::core::grow(layout.cells, Layout_t::options.particle_ghost_width);
    auto const nlgb     = (*in.nlgb)[i];

    for (auto& pop : ions)
    {
        double const coef1 = pop.charge() * (0.5 * in.dt / pop.mass());
        // plain views (basic::, no names: device copyable), copied per thread for the deposit
        auto rhop = untiled_view(pop.particleDensity());
        auto flux = untiled_view(pop.flux());

        auto const launch = [&]<auto type>(auto const& particles) {
            using Span_t
                = SoAConstSpanParticles<dim, alloc_mode, std::decay_t<decltype(particles)>::spec>;
            Span_t const ps{particles};
            if (ps.size() == 0)
                return;
            // not mutable: the captures are read in place from the launch's parameters (writing
            //  through a capture copies the whole closure into each thread's local memory); the
            //  deposit writes through its own copies of the two views
            damn::kernel::launch(in.streamer.streams[i], ps.size(), [=] DAMN_ALL() {
                auto particle = ps.copy(damn::kernel::idx());
                if (!push_particle<type>(particle, emv, layout, ghostBox, halfdt, coef1))
                    return;

                // level ghosts as domain particles: each is held by one patch only
                if (isIn(particle.iCell(), nlgb))
                {
                    auto rho = rhop;
                    auto F   = flux;
                    Deposit_t{}.particleToMesh(particle, rho, F, layout);
                }
            });
        };

        launch.template operator()<ParticleType::Domain>(pop.domainParticles());
        launch.template operator()<ParticleType::LevelGhost>(pop.levelGhostParticles());
    }
#else
    throw std::runtime_error("NEEDS GPU IMPL!");
#endif
}


template<typename ModelAccessor, typename Interpolator>
template<auto type>
void MultiBorisBackend<LayoutMode::AoS, ModelAccessor, Interpolator>::push_all(auto& particles,
                                                                               auto&&... args)
{
    per_particle</*store=*/true>(particles, [&](auto& particle) { push<type>(particle, args...); });
}


template<typename ModelAccessor, typename Interpolator>
template<auto type>
void MultiBorisBackend<LayoutMode::AoS, ModelAccessor, Interpolator>::push_copies_and_deposit(
    auto const& particles, auto& pop, auto&&... args)
{
    auto&& [em, layout, boxing, halfdt, coef1, interp] = std::forward_as_tuple(args...);

    auto& rhoP = pop.particleDensity();
    auto& flux = pop.flux();

    per_particle</*store=*/false>(particles, [&](auto& particle) { // pushes a copy
        if (!push<type>(particle, args...))
            return;

        // level ghosts as domain particles: each is held by one patch only
        bool const deposits = isIn(particle.iCell(), boxing.nonLevelGhostBox);

        if (deposits)
            interp.particleToMesh(particle, rhoP, flux, layout);
    });
}



// ── Per-tile functors (shared between CPU and GPU, and every dispatch) ─────────────────

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_AOS_MOVING_HPP
