#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_FLAT_MOVER_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_FLAT_MOVER_HPP

// FlatParallelParticlesSynchronisedMover: a level's untiled patches on damn's pools:
//  doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md

#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/interpolator/interpolating.hpp"
#include "plamn/core/numerics/interpolator/interpolator.hpp"
#include "plamn/core/numerics/moments/moments.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/movers/def_movers.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/particles_moving.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/syncing/particles_syncing.hpp"

#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/logger.hpp"

#include "phlop/timing/scope.hpp"

#include <array>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>

namespace plamn::core
{

/**
 * @brief FlatParallelParticlesSynchronisedMover is ParallelParticlesSynchronisedMover for untiled
 * layouts (AoS): untiled fields, so a patch is the unit of work rather than a tile.
 */
template<typename Particles_t, typename Layout>
class FlatParallelParticlesSynchronisedMover
{
    static constexpr auto dimension    = Layout::dimension;
    static constexpr auto interp_order = Layout::options.interp_order;
    using Interpolator_t               = Interpolator<Layout::options>;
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


private:
    // the layout's deposit: the domain's on the level's work graph (ParticlesDepositor), or a
    //  patch at a time
    static constexpr auto dspec_ = depositor_spec<Particles_t>();
    // a backend syncing the level at once (syncs_level: SoAChunkedWinTS, by tile on its graph)
    template<typename Accessor>
    using backend_t = MultiBoris<std::remove_reference_t<Accessor>, Interpolator_t>::Backend;
    template<typename Accessor>
    static constexpr bool syncs_level_ = requires { backend_t<Accessor>::syncs_level; };
    template<typename Accessor>
    static constexpr bool settles_level_
        = requires(Accessor& a) { backend_t<Accessor>::settle_level(a); };

public:
    template<typename Accessor>
    static constexpr bool settles = settles_level_<Accessor>;

    // after the domain deposit: particles a backend left in other tiles' cells (SoAChunkedWinTS's
    //  halos) to the tiles owning them; nothing for the others
    template<typename Accessor>
    static void settle(Accessor& accessor)
        requires(settles_level_<Accessor>)
    {
        DAMN_LOG_SCOPE(2, "FlatParallelParticlesSynchronisedMover::settle");
        backend_t<Accessor>::settle_level(accessor);
    }
    template<typename Accessor>
    static void settle(Accessor& /*accessor*/)
        requires(!settles_level_<Accessor>)
    {
    }
    // settle(accessor) as a callable bound to this thread's push, to run on another thread
    template<typename Accessor>
    static auto settler(Accessor const& accessor)
        requires(settles_level_<Accessor>)
    {
        return backend_t<Accessor>::settler(accessor);
    }

private:
    static void per_patch(auto& accessor, auto const& fn);
    template<MoveSpec spec>
    static void sync_(auto& accessor, PatchBoxings auto const& boxings)
        requires(syncs_level_<decltype(accessor)>);
    template<MoveSpec spec>
    static void sync_(auto& accessor, PatchBoxings auto const& boxings)
        requires(!syncs_level_<decltype(accessor)>);
    // the domain's deposit before the patches': on the graph (it zeroes the moments first), or
    //  the moments zeroed for the patches' (deposit_patch_)
    static void deposit_domain_(auto& accessor, auto&& reset_moments)
        requires(deposits_on_graph<dspec_>);
    static void deposit_domain_(auto& accessor, auto&& reset_moments)
        requires(!deposits_on_graph<dspec_>);
    // a patch's deposit: its domain's (unless on the graph) and its patch ghosts'
    static void deposit_patch_(auto& interp, auto& pop, auto const& layout)
        requires(deposits_on_graph<dspec_>);
    static void deposit_patch_(auto& interp, auto& pop, auto const& layout)
        requires(!deposits_on_graph<dspec_>);

    double dt_ = 0;
};


template<typename Particles_t, typename Layout>
void FlatParallelParticlesSynchronisedMover<Particles_t, Layout>::per_patch(auto& accessor,
                                                                            auto const& fn)
{
    damn::core::ThreadPool::INSTANCE().patch_exec(
        accessor.size(), [&](auto const i) { return accessor[i]; }, fn);
}


template<typename Particles_t, typename Layout>
void FlatParallelParticlesSynchronisedMover<Particles_t, Layout>::updatePopulations(
    auto& accessor, PatchBoxings auto const& boxings, double const& dt, UpdaterMode mode)
{
    if (mode == UpdaterMode::domain_only)
        update<copy_spec>(accessor, boxings, dt);
    else
        update<all_spec>(accessor, boxings, dt);
}


template<typename Particles_t, typename Layout>
template<MoveSpec spec, DepositSpec deposit_spec>
void FlatParallelParticlesSynchronisedMover<Particles_t, Layout>::update(
    auto& accessor, PatchBoxings auto const& boxings, double const& dt)
{
    check_move_spec<spec>();
    DAMN_LOG_SCOPE(2, "FlatParallelParticlesSynchronisedMover::updatePopulations");

    if (accessor.size() == 0)
        return;

    dt_ = dt;

    using Accessor_t = std::remove_reference_t<decltype(accessor)>;
    MultiBoris<Accessor_t, Interpolator_t> multi_boris{dt_, accessor};

    auto const reset_moments = [&]() {
        DAMN_LOG_SCOPE(2,
                       "FlatParallelParticlesSynchronisedMover::updatePopulations::reset_moments");
        per_patch(accessor, [](auto& view) { resetMoments(std::get<0>(view.args)); });
    };

    if constexpr (spec.copy)
    {
        reset_moments();
        DAMN_LOG_SCOPE(2, "FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy");
        multi_boris.template move<MultiBorisMode::COPY>(boxings);
        return;
    }

    {
        DAMN_LOG_SCOPE(2, "FlatParallelParticlesSynchronisedMover::updatePopulations::move");
        multi_boris.move(boxings);
    }

    if constexpr (spec.sync)
        sync_<spec>(accessor, boxings);
    else if constexpr (!spec.copy) // a COPY push returned above
        unsort_unsynced<Particles_t>(accessor);

    if constexpr (spec.deposit)
    {
        DAMN_LOG_SCOPE(2, "FlatParallelParticlesSynchronisedMover::updatePopulations::deposit");
        deposit_domain_(accessor, reset_moments);
        per_patch(accessor, [&](auto& view) {
            auto const& layout = boxings.at(view.patchID()).layout;
            Interpolating_t interp;
            for (auto& pop : std::get<0>(view.args))
                deposit_patch_(interp, pop, layout);
        });
        settle(accessor);
    }
}


template<typename Particles_t, typename Layout>
template<MoveSpec spec>
void FlatParallelParticlesSynchronisedMover<Particles_t, Layout>::sync_(
    auto& accessor, PatchBoxings auto const& boxings)
    requires(syncs_level_<decltype(accessor)>)
{
    DAMN_LOG_SCOPE(2, "FlatParallelParticlesSynchronisedMover::updatePopulations::sync_level");
    backend_t<decltype(accessor)>::template sync_level<spec>(accessor, boxings);
}
template<typename Particles_t, typename Layout>
template<MoveSpec spec>
void FlatParallelParticlesSynchronisedMover<Particles_t, Layout>::sync_(
    auto& accessor, PatchBoxings auto const& boxings)
    requires(!syncs_level_<decltype(accessor)>)
{
    DAMN_LOG_SCOPE(2, "FlatParallelParticlesSynchronisedMover::updatePopulations::per_patch");
    per_patch(accessor, [&](auto& view) {
        auto const& boxing = boxings.at(view.patchID());
        for (auto& pop : std::get<0>(view.args))
        {
            {
                DAMN_LOG_SCOPE(2, "FlatParallelParticlesSynchronisedMover::post_move_sync");
                core::post_push_sync<spec>(pop.domainParticles(), pop.patchGhostParticles(),
                                           pop.levelGhostParticles(), boxing);
            }
            if constexpr (is_chunked(Particles_t::layout_mode))
            {
                DAMN_LOG_SCOPE(2, "FlatParallelParticlesSynchronisedMover::on_moved");
                // chunks stale after the push and the sync, but the domain's (resettled)
                if (!pop.domainParticles().sorted())
                    pop.domainParticles().template on_moved<ParticleType::Domain>();
                pop.patchGhostParticles().template on_moved<ParticleType::PatchGhost>();
                pop.levelGhostParticles().template on_moved<ParticleType::LevelGhost>();
            }
        }
    });
}

template<typename Particles_t, typename Layout>
void FlatParallelParticlesSynchronisedMover<Particles_t, Layout>::deposit_domain_(auto& accessor,
                                                                                  auto&&)
    requires(deposits_on_graph<dspec_>)
{
    ParticlesDepositor<dspec_, std::remove_reference_t<decltype(accessor)>>{accessor}
        .template operator()<ParticleType::Domain>()
        .join();
}
template<typename Particles_t, typename Layout>
void FlatParallelParticlesSynchronisedMover<Particles_t, Layout>::deposit_domain_(
    auto&, auto&& reset_moments)
    requires(!deposits_on_graph<dspec_>)
{
    reset_moments();
}

template<typename Particles_t, typename Layout>
void FlatParallelParticlesSynchronisedMover<Particles_t, Layout>::deposit_patch_(auto& interp,
                                                                                 auto& pop,
                                                                                 auto const& layout)
    requires(deposits_on_graph<dspec_>)
{
    interp.particleToMesh(pop.patchGhostParticles(), layout, pop.particleDensity(), pop.flux());
}
template<typename Particles_t, typename Layout>
void FlatParallelParticlesSynchronisedMover<Particles_t, Layout>::deposit_patch_(auto& interp,
                                                                                 auto& pop,
                                                                                 auto const& layout)
    requires(!deposits_on_graph<dspec_>)
{
    interp.particleToMesh(pop.domainParticles(), layout, pop.particleDensity(), pop.flux());
    interp.particleToMesh(pop.patchGhostParticles(), layout, pop.particleDensity(), pop.flux());
}

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_FLAT_MOVER_HPP
