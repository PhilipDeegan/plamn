#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_AOS_MAPPED_MOVER_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_AOS_MAPPED_MOVER_HPP

// ParticlesSynchronisedMover: one AoSMapped patch:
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
#include "mkn/kul/for.hpp"
#include "mkn/kul/meta.hpp"
#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core
{

// the range push AoSMapped's mover uses (the old pusher interface)
template<std::size_t dim>
class BorisPusher
{
public:
    BorisPusher() {} // default for shared_ptr usage
    BorisPusher(std::array<double, dim> const& ms, double const ts) { setMeshAndTimeStep(ms, ts); }

    // This move function should be considered when being used so that all particles are pushed
    // twice
#if 0
    auto move(auto const& rangeIn, auto& rangeOut,
                       auto const& emFields, double charge, double mass, auto& interpolator,
                       auto const& particleIsNotLeaving, BoundaryCondition& bc,
                       auto const& layout)
    {
            // push the particles of half a step
            // rangeIn : t=n, rangeOut : t=n+1/Z
            // get a pointer on the first particle of rangeOut that leaves the patch
            auto firstLeaving
                = pushStep_(rangeIn, rangeOut, particleIsNotLeaving, PushStep::PrePush);

            // apply boundary condition on the particles in [firstLeaving, rangeOut.end[
            // that actually leave through a physical boundary condition
            // get a pointer on the new end of rangeOut. Particles passed newEnd
            // are those that have left the patch through a non-physical boundary
            // they should be discarded now
            auto newEnd = bc.applyOutgoingParticleBC(firstLeaving, rangeOut.end());

            rangeOut = damn::core::makeRange(rangeOut.begin(), std::move(newEnd));

            // get electromagnetic fields interpolated on the particles of rangeOut
            // stop at newEnd.
            interpolator(rangeOut.begin(), rangeOut.end(), emFields, layout);

            // get the particle velocity from t=n to t=n+1
            accelerate_(rangeOut, rangeOut, charge, mass);

            // now advance the particles from t=n+1/2 to t=n+1 using v_{n+1} just calculated
            // and get a pointer to the first leaving particle
            firstLeaving = pushStep_(rangeOut, rangeOut, particleIsNotLeaving, PushStep::PostPush);

            // apply BC on the leaving particles that leave through physical BC
            // and get pointer on new End, discarding particles leaving elsewhere
            newEnd = bc.applyOutgoingParticleBC(firstLeaving, rangeOut.end());

            rangeOut = damn::core::makeRange(rangeOut.begin(), std::move(newEnd));

            return rangeOut.end();
    }
#endif


    auto move(auto const& rangeIn, auto& rangeOut, auto const& emFields, double charge, double mass,
              auto& interpolator, auto const& layout, auto firstSelector, auto secondSelector)
    {
        if (rangeIn.size() == 0)
            return rangeOut;

        DAMN_LOG_SCOPE(2, "Boris::move_no_bc");

        // rangeIn : t=n, rangeOut : t=n+1/2
        // no partition on this step: it keeps all domain and ghost particles consistent
        prePushStep_(rangeIn, rangeOut);

        rangeOut = firstSelector(rangeOut);

        double const dto2m = 0.5 * dt_ / mass;
        double const coef1 = charge * dto2m;

        for (auto idx = rangeOut.ibegin(); idx < rangeOut.iend(); ++idx)
        {
            auto& particles = rangeOut.array();

            auto const local_em = interpolator.m2p(particles[idx], emFields, layout);
            accelerate_(particles, local_em, coef1, idx);

            try
            {
                postPushStep_(rangeOut.array(), idx, halfDtOverDl_);
            }
            catch (plamn::core::DictionaryException const& bex)
            {
                auto ex            = bex;
                auto const& [e, b] = local_em;
                for (std::uint16_t i = 0; i < 3; ++i)
                    ex("E_" + std::to_string(i), std::to_string(e[i]));
                for (std::uint16_t i = 0; i < 3; ++i)
                    ex("B_" + std::to_string(i), std::to_string(b[i]));
                ex("level", std::to_string(layout.level));
                throw ex;
            }
        }

        return secondSelector(rangeOut);
    }


    void setMeshAndTimeStep(std::array<double, dim> const& ms, double const ts) DAMN_ALL
    {
        std::transform(std::begin(ms), std::end(ms), std::begin(halfDtOverDl_),
                       [ts](double const& x) { return 0.5 * ts / x; });
        dt_ = ts;
    }


private:
    void prePushStep_(auto const& rangeIn, auto& rangeOut)
    {
        using Particles                  = std::decay_t<decltype(rangeIn.array())>;
        static constexpr auto alloc_mode = Particles::alloc_mode;

        auto& inParticles  = rangeIn.array();
        auto& outParticles = rangeOut.array();
        for (auto inIdx = rangeIn.ibegin(), outIdx = rangeOut.ibegin(); inIdx < rangeIn.iend();
             ++inIdx, ++outIdx)
        {
            outParticles[outIdx] = inParticles[inIdx];

            auto out = outParticles.begin() + outIdx;

            std::array<int, dim> newCell;
            try
            {
                newCell = boris::advance<alloc_mode>(mkn::kul::deref(out), halfDtOverDl_);
            }
            catch (boris::MoveTwoCellException const& e)
            {
                std::stringstream ss;
                ss << "PrePush Particle moved 2 cells with delta/vel: ";
                ss << e.delta << "/" << e.vel;
                throw plamn::core::DictionaryException{}("cause", ss.str());
            }

            if constexpr (mkn::kul::any_in(Particles::layout_mode, LayoutMode::AoSMapped))
            {
                if (newCell != inParticles[inIdx].iCell())
                    outParticles.change_icell(newCell, outIdx);
            }
            else
                outParticles[outIdx].iCell() = newCell;
        }
    }

    template<typename Particles>
    void static postPushStep_(Particles& particles, std::size_t idx,
                              std::array<double, dim> halfDtOverDl)
    {
        static constexpr auto alloc_mode = Particles::alloc_mode;
        auto particle                    = particles.begin() + idx;

        std::array<int, dim> newCell;
        try
        {
            newCell = boris::advance<alloc_mode>(mkn::kul::deref(particle), halfDtOverDl);
        }
        catch (boris::MoveTwoCellException const& e)
        {
            std::stringstream ss;
            ss << "PostPush Particle moved 2 cells with delta/vel: ";
            ss << e.delta << "/" << e.vel;
            throw plamn::core::DictionaryException{}("cause", ss.str());
        }

        if constexpr (mkn::kul::any_in(Particles::layout_mode, LayoutMode::AoSMapped))
        {
            if (newCell != particles[idx].iCell())
                particles.change_icell(newCell, idx);
        }
        else
            particles[idx].iCell() = newCell;
    }

    void static accelerate_(auto& particles, auto const& particleEB, double const coef1,
                            std::size_t const idx) DAMN_ALL
    {
        auto particle = particles.begin() + idx;
        boris::accelerate(mkn::kul::deref(particle), particleEB, coef1);
    }


    std::array<double, dim> halfDtOverDl_;
    double dt_;
};


/**
 * @brief ParticlesSynchronisedMover moves/deposits a single patch's ions/electromag, given
 * directly. Mode all moves only (deposit_domain after the exchange), domain_only deposits the
 * pushed copies.
 */
template<typename Particles_t, typename Layout>
class ParticlesSynchronisedMover
{
    static constexpr auto dimension    = Layout::dimension;
    static constexpr auto interp_order = Layout::options.interp_order;
    using ParticleRange                = damn::core::IndexRange<Particles_t>;
    using Selector_t                   = std::function<ParticleRange(ParticleRange&)>;
    using Interpolator                 = plamn::core::Interpolator<dimension, interp_order>;
    using BoundaryCondition            = plamn::core::BoundaryCondition<dimension, interp_order>;
    using Pusher                       = plamn::core::BorisPusher<dimension>;

public:
    using Boxing_t = UpdaterCellMapSelectionBoxing<Selector_t, Layout>;

    MoveSpec constexpr static all_spec{}; // push and sync, the domain deposit after the exchange

    void updatePopulations(auto& ions, auto const& em, Boxing_t const& boxing, double dt,
                           UpdaterMode mode = UpdaterMode::all);

    // its in place push syncs as it goes (updateAll_): no spec without the sync
    template<MoveSpec spec, DepositSpec deposit_spec = DepositSpec{}>
    void update(auto& ions, auto const& em, Boxing_t const& boxing, double dt);

    // mode all moves only: the domain deposit, after the exchange (deposit_domain)
    static void depositDomain(auto& ions, auto const& layout)
    {
        deposit_domain<dimension, interp_order>(ions, layout);
    }

    void reset() { tmp_particles_ = Particles_t{}; }

private:
    void updateAndDepositDomain_(auto& ions, auto const& em, Boxing_t const& boxing);
    void updateAll_(auto& ions, auto const& em, Boxing_t const& boxing);

    Pusher pusher_;
    Interpolator interpolator_;
    std::optional<Particles_t> tmp_particles_;
};


template<typename Particles_t, typename Layout>
void ParticlesSynchronisedMover<Particles_t, Layout>::updatePopulations(auto& ions, auto const& em,
                                                                        Boxing_t const& boxing,
                                                                        double dt, UpdaterMode mode)
{
    if (mode == UpdaterMode::domain_only)
        update<copy_spec>(ions, em, boxing, dt);
    else
        update<all_spec>(ions, em, boxing, dt);
}

template<typename Particles_t, typename Layout>
template<MoveSpec spec, DepositSpec deposit_spec>
void ParticlesSynchronisedMover<Particles_t, Layout>::update(auto& ions, auto const& em,
                                                             Boxing_t const& boxing, double dt)
{
    check_move_spec<spec>();
    static_assert(spec.copy or spec.sync, "AoSMapped: its in place push syncs as it goes");
    DAMN_LOG_SCOPE(3, "ParticlesSynchronisedMover::updatePopulations");

    pusher_.setMeshAndTimeStep(boxing.layout.dx, dt);

    if constexpr (spec.copy)
    {
        resetMoments(ions);
        updateAndDepositDomain_(ions, em, boxing);
    }
    else
    {
        updateAll_(ions, em, boxing);
        if constexpr (spec.deposit)
            depositDomain(ions, boxing.layout);
    }
}


// moments from time n to n+1 without updating the particles, which stay at time n
template<typename Particles_t, typename Layout>
void ParticlesSynchronisedMover<Particles_t, Layout>::updateAndDepositDomain_(
    auto& ions, auto const& em, Boxing_t const& boxing)
{
    DAMN_LOG_SCOPE(3, "ParticlesSynchronisedMover::updateAndDepositDomain_");

    auto const& layout = boxing.layout;

    for (auto& pop : ions)
    {
        tmp_particles_ = pop.domainParticles();
        auto& domain   = *tmp_particles_;

        auto outRange = damn::core::makeIndexRange(domain);
        auto allowed  = outRange
            = pusher_.move(outRange, outRange, em, pop.charge(), pop.mass(), interpolator_, layout,
                           boxing.noop, boxing.inNonLevelGhostBox);

        interpolator_(allowed, pop.particleDensity(), pop.flux(), layout);

        // level ghosts: pushed while in the ghost box, deposited where they land on the level,
        //  as domain particles (each is held by one patch only)

        auto pushAndAccumulateGhosts = [&](auto const& inputArray) {
            tmp_particles_ = inputArray;

            auto outRange = damn::core::makeIndexRange(*tmp_particles_);

            auto enteredInDomain
                = pusher_.move(outRange, outRange, em, pop.charge(), pop.mass(), interpolator_,
                               layout, boxing.inGhostBox, boxing.inNonLevelGhostBox);

            interpolator_(enteredInDomain, pop.particleDensity(), pop.flux(), layout);
        };

        // !TODO REVISE! patch ghosts entering the domain: doc/core/numerics/
        //  particles_synchronised_mover/particles_synchronised_mover.md

        if (pop.levelGhostParticles().size())
            pushAndAccumulateGhosts(pop.levelGhostParticles());
    }
}


// moments and particles from time n to n+1
template<typename Particles_t, typename Layout>
void ParticlesSynchronisedMover<Particles_t, Layout>::updateAll_(auto& ions, auto const& em,
                                                                 Boxing_t const& boxing)
{
    DAMN_LOG_SCOPE(1, "ParticlesSynchronisedMover::updateAll_");

    auto const& layout = boxing.layout;

    for (auto& pop : ions)
    {
        auto& domainParticles = pop.domainParticles();
        auto domainPartRange  = damn::core::makeIndexRange(domainParticles);

        auto inDomain = pusher_.move(domainPartRange, domainPartRange, em, pop.charge(), pop.mass(),
                                     interpolator_, layout, boxing.noop, boxing.inOwnedDomain);

        auto now_ghosts
            = damn::core::makeRange(domainParticles, inDomain.iend(), domainParticles.size());
        auto const not_level_ghosts = boxing.inNonLevelGhostBox(now_ghosts);

        auto& patchGhost = pop.patchGhostParticles();
        patchGhost.reserve(patchGhost.size() + not_level_ghosts.size());
        std::copy(not_level_ghosts.begin(), not_level_ghosts.end(), std::back_inserter(patchGhost));

        DAMN_DEBUG_DO({
            auto const outsideGhostBox = boxing.outsideGhostBox(now_ghosts);
            for (auto const& particle : outsideGhostBox)
            {
                DAMN_LOG_LINE_SS(particle);
                auto const nearbyBox
                    = damn::core::grow(damn::core::Box(particle.iCell(), particle.iCell()), 3);
                for (auto const& xyz : em.E)
                    if (auto const overlap = nearbyBox * qty_ghost_box(layout, xyz))
                        for_each_amr_local(layout, *overlap, [&](auto const& bix, auto const& lix) {
                            DAMN_LOG_LINE_SS(xyz.name() << " at:" << bix << ":" << xyz(lix));
                        });
            }
            if (outsideGhostBox.size())
                throw plamn::core::DictionaryException{}("ID", "Updater::outsideGhostBox");
        })

        domainParticles.erase(now_ghosts);

        if (pop.levelGhostParticles().size())
        {
            auto particleRange = damn::core::makeIndexRange(pop.levelGhostParticles());
            auto inGhostLayerRange
                = pusher_.move(particleRange, particleRange, em, pop.charge(), pop.mass(),
                               interpolator_, layout, boxing.inGhostBox, boxing.inGhostLayer);

            auto& particleArray = particleRange.array();
            particleArray.export_particles(domainParticles,
                                           [&](auto const& cell) { return boxing.isOwned(cell); });
            // in another patch's cell: handed to it, as a patch ghost
            particleArray.export_particles(pop.patchGhostParticles(), [&](auto const& cell) {
                return !boxing.isOwned(cell)
                       and (isIn(cell, boxing.domainBox)
                            or isIn(damn::core::Point{cell}, boxing.nonLevelGhostBox));
            });

            particleArray.erase(damn::core::makeRange(particleArray, inGhostLayerRange.iend(),
                                                      particleArray.size()));
        }
    }
}

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_AOS_MAPPED_MOVER_HPP
