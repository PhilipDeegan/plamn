#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_AOS_MAPPED_MOVER_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_AOS_MAPPED_MOVER_HPP

// ParticlesSynchronisedMover: one AoSMapped patch:
//  doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md

#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/errors.hpp"
#include "plamn/core/numerics/boundary_condition/boundary_condition.hpp"
#include "plamn/core/numerics/interpolator/interpolator.hpp"
#include "plamn/core/numerics/moments/moments.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/movers/def_movers.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/aos_moving.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/def_moving.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"
#include "plamn/core/numerics/pusher/boris.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/geometry/range.hpp"
#include "damn/core/logger.hpp"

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
#include <string>
#include <type_traits>

namespace plamn::core
{

// a mover of AoSMapped patches: an accessor's patches one after another, on the calling thread (the
//  caller threads them: caller_threads_patches)
template<MoverSpec spec, typename Accessor_t>
    requires(spec.layout == LayoutMode::AoSMapped and spec.alloc == damn::AllocatorMode::CPU)
class ParticlesSynchronisedMover<spec, Accessor_t>
{
    using Layout_t                     = Accessor_t::Layout_t;
    static constexpr auto dimension    = Layout_t::dimension;
    static constexpr auto interp_order = Layout_t::options.interp_order;
    using Interpolator_t               = Interpolator<dimension, interp_order, /*atomic=*/false>;

public:
    explicit ParticlesSynchronisedMover(Accessor_t& accessor_)
        : accessor{accessor_}
    {
    }

    // the predictor's: copies pushed and deposited, the particles stay at time n
    void move_copy(PatchBoxings auto const& boxings, double const dt)
    {
        update<copy_spec>(boxings, dt);
    }

    // the corrector's: pushed in place to n+1, placed in their arrays as they go; the domain
    //  deposit after the exchange (deposit_domain)
    void move(PatchBoxings auto const& boxings, double const dt)
    {
        update<MoveSpec{}>(boxings, dt);
    }

    // its in place push syncs as it goes: no spec without the sync
    template<MoveSpec mspec, DepositSpec deposit_spec = DepositSpec{}>
    void update(PatchBoxings auto const& boxings, double dt);

    static void depositDomain(auto& ions, auto const& layout)
    {
        deposit_domain<dimension, interp_order>(ions, layout);
    }

private:
    // copies pushed in batches and deposited where they land: no copy of the arrays, the cell
    //  maps untouched (as PHARE's IonUpdater)
    static constexpr std::size_t copy_batch = 1024;
    void move_copy_(auto& view, PatchBoxings auto const& boxings, double dt);
    // in place
    static void move_(auto& ions, auto const& em, auto const& boxing, double dt);
    // half a step of every particle of the range (its array's cell map following)
    static void advance_(auto& range, auto const& halfdt);
    // the fields at every particle of the range, its acceleration, half a step
    static void accelerate_advance_(auto& range, auto const& em, auto const& layout,
                                    auto const& halfdt, double coef1);

    Accessor_t& accessor;
};


template<MoverSpec spec, typename Accessor_t>
    requires(spec.layout == LayoutMode::AoSMapped and spec.alloc == damn::AllocatorMode::CPU)
template<MoveSpec mspec, DepositSpec deposit_spec>
void ParticlesSynchronisedMover<spec, Accessor_t>::update(PatchBoxings auto const& boxings,
                                                          double const dt)
{
    check_move_spec<mspec>();
    static_assert(mspec.copy or mspec.sync, "AoSMapped: its in place push syncs as it goes");
    DAMN_LOG_SCOPE(3, "ParticlesSynchronisedMover::updatePopulations");

    for (std::size_t i = 0; i < accessor.size(); ++i)
    {
        auto view          = accessor[i];
        auto& [ions, em]   = view.args;
        auto const& boxing = boxings.at(view.patchID());
        if constexpr (mspec.copy)
            move_copy_(view, boxings, dt);
        else
        {
            move_(ions, em, boxing, dt);
            if constexpr (mspec.deposit)
                depositDomain(ions, boxing.layout);
        }
    }
}


template<MoverSpec spec, typename Accessor_t>
    requires(spec.layout == LayoutMode::AoSMapped and spec.alloc == damn::AllocatorMode::CPU)
void ParticlesSynchronisedMover<spec, Accessor_t>::move_copy_(auto& view,
                                                              PatchBoxings auto const& boxings,
                                                              double const dt)
{
    DAMN_LOG_SCOPE(3, "ParticlesSynchronisedMover::move_copy");

    auto& [ions, em]   = view.args;
    auto const& layout = view.layout;
    auto const& boxing = boxings.at(view.patchID());
    resetMoments(ions);

    std::array<double, dimension> halfdt;
    for (std::size_t d = 0; d < dimension; ++d)
        halfdt[d] = 0.5 * dt / layout.dx[d];
    Interpolator_t interp;

    for (auto& pop : ions)
    {
        double const coef1 = pop.charge() * 0.5 * dt / pop.mass();
        auto& rho          = pop.particleDensity();
        auto& flux         = pop.flux();

        // in batches (a thread's buffer, in cache), three passes each: the first half step, the
        //  fields with the acceleration and the second half step (those kept to the front), the
        //  deposit; first_kept: whether a copy is pushed on after its first half step
        auto const batched = [&](auto const& particles, auto&& first_kept) {
            using Particle_t = std::decay_t<decltype(particles[0])>;
            static thread_local std::array<Particle_t, copy_batch> batch;
            for (std::size_t base = 0; base < particles.size(); base += copy_batch)
            {
                std::size_t const n = (std::min)(copy_batch, particles.size() - base);
                std::size_t m       = 0;
                for (std::size_t j = 0; j < n; ++j)
                {
                    batch[m]         = particles[base + j];
                    batch[m].iCell() = boris::advance<damn::AllocatorMode::CPU>(batch[m], halfdt);
                    if (first_kept(batch[m].iCell()))
                        ++m;
                }
                std::size_t k = 0;
                for (std::size_t j = 0; j < m; ++j)
                {
                    boris::accelerate(batch[j], interp.m2p(batch[j], em, layout), coef1);
                    batch[j].iCell() = boris::advance<damn::AllocatorMode::CPU>(batch[j], halfdt);
                    // level ghosts as domain particles: each is held by one patch only
                    if (isIn(batch[j].iCell(), boxing.nonLevelGhostBox))
                        batch[k++] = batch[j];
                }
                for (std::size_t j = 0; j < k; ++j)
                    interp.particleToMesh(batch[j], rho, flux, layout);
            }
        };

        batched(pop.domainParticles(), [](auto const&) { return true; });
        // those out of the ghost box after the first half step: no fields there
        batched(pop.levelGhostParticles(),
                [&](auto const& cell) { return isIn(cell, boxing.ghostBox); });
    }
}


// moments and particles from time n to n+1: the domain's owned particles stay, those in the non
//  level ghost boxes go to the patch ghosts; level ghosts out of the ghost box after the first half
//  step are dropped before their fields are read, owned ones go to the domain, those in another
//  patch's cell to the patch ghosts, those still in the level ghost layer stay
template<MoverSpec spec, typename Accessor_t>
    requires(spec.layout == LayoutMode::AoSMapped and spec.alloc == damn::AllocatorMode::CPU)
void ParticlesSynchronisedMover<spec, Accessor_t>::move_(auto& ions, auto const& em,
                                                         auto const& boxing, double const dt)
{
    DAMN_LOG_SCOPE(1, "ParticlesSynchronisedMover::updateAll_");

    auto const& layout = boxing.layout;
    std::array<double, dimension> halfdt;
    for (std::size_t d = 0; d < dimension; ++d)
        halfdt[d] = 0.5 * dt / layout.dx[d];

    for (auto& pop : ions)
    {
        double const coef1 = pop.charge() * 0.5 * dt / pop.mass();

        auto& domainParticles = pop.domainParticles();
        auto domainPartRange  = damn::core::makeIndexRange(domainParticles);
        advance_(domainPartRange, halfdt);
        accelerate_advance_(domainPartRange, em, layout, halfdt, coef1);
        auto inDomain = boxing.inOwnedDomain(domainPartRange);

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
            advance_(particleRange, halfdt);
            auto inGhostBox = boxing.inGhostBox(particleRange);
            accelerate_advance_(inGhostBox, em, layout, halfdt, coef1);
            auto const inGhostLayerRange = boxing.inGhostLayer(inGhostBox);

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


template<MoverSpec spec, typename Accessor_t>
    requires(spec.layout == LayoutMode::AoSMapped and spec.alloc == damn::AllocatorMode::CPU)
void ParticlesSynchronisedMover<spec, Accessor_t>::advance_(auto& range, auto const& halfdt)
{
    auto& particles = range.array();
    for (auto idx = range.ibegin(); idx < range.iend(); ++idx)
        try
        {
            auto const cell = boris::advance<damn::AllocatorMode::CPU>(particles[idx], halfdt);
            if (cell != particles[idx].iCell())
                particles.change_icell(cell, idx);
        }
        catch (boris::MoveTwoCellException const& e)
        {
            throw plamn::core::DictionaryException{}(
                "cause", "PrePush Particle moved 2 cells with delta/vel: " + std::to_string(e.delta)
                             + "/" + std::to_string(e.vel));
        }
}


template<MoverSpec spec, typename Accessor_t>
    requires(spec.layout == LayoutMode::AoSMapped and spec.alloc == damn::AllocatorMode::CPU)
void ParticlesSynchronisedMover<spec, Accessor_t>::accelerate_advance_(auto& range, auto const& em,
                                                                       auto const& layout,
                                                                       auto const& halfdt,
                                                                       double const coef1)
{
    Interpolator<dimension, interp_order> interpolator;
    auto& particles = range.array();
    for (auto idx = range.ibegin(); idx < range.iend(); ++idx)
    {
        auto const local_em = interpolator.m2p(particles[idx], em, layout);
        boris::accelerate(particles[idx], local_em, coef1);
        try
        {
            auto const cell = boris::advance<damn::AllocatorMode::CPU>(particles[idx], halfdt);
            if (cell != particles[idx].iCell())
                particles.change_icell(cell, idx);
        }
        catch (boris::MoveTwoCellException const& e)
        {
            auto ex = plamn::core::DictionaryException{}(
                "cause", "PostPush Particle moved 2 cells with delta/vel: "
                             + std::to_string(e.delta) + "/" + std::to_string(e.vel));
            auto const& [E, B] = local_em;
            for (std::uint16_t i = 0; i < 3; ++i)
                ex("E_" + std::to_string(i), std::to_string(E[i]));
            for (std::uint16_t i = 0; i < 3; ++i)
                ex("B_" + std::to_string(i), std::to_string(B[i]));
            ex("level", std::to_string(layout.level));
            throw ex;
        }
    }
}

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_AOS_MAPPED_MOVER_HPP
