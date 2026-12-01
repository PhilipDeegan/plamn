#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_FLAT_MOVER_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_FLAT_MOVER_HPP

// FlatParallelParticlesSynchronisedMover: a level's untiled patches on damn's pools:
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
 * @brief FlatParallelParticlesSynchronisedMover is ParallelParticlesSynchronisedMover for untiled
 * layouts (AoS): untiled fields, so a patch is the unit of work rather than a tile.
 */
template<typename Particles_t, typename Layout>
class FlatParallelParticlesSynchronisedMover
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

private:
    static void per_patch(auto& accessor, auto const& fn);
    template<MoveSpec spec>
    static void sync_(auto& accessor, PatchBoxings auto const& boxings);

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

    if constexpr (spec.deposit)
    {
        reset_moments();
        DAMN_LOG_SCOPE(2, "FlatParallelParticlesSynchronisedMover::updatePopulations::deposit");
        per_patch(accessor, [&](auto& view) {
            auto const& layout = boxings.at(view.patchID()).layout;
            Interpolating_t interp;
            for (auto& pop : std::get<0>(view.args))
            {
                interp.particleToMesh(pop.domainParticles(), layout, pop.particleDensity(),
                                      pop.flux());
                interp.particleToMesh(pop.patchGhostParticles(), layout, pop.particleDensity(),
                                      pop.flux());
            }
        });
    }
}


template<typename Particles_t, typename Layout>
template<MoveSpec spec>
void FlatParallelParticlesSynchronisedMover<Particles_t, Layout>::sync_(
    auto& accessor, PatchBoxings auto const& boxings)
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

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_FLAT_MOVER_HPP
