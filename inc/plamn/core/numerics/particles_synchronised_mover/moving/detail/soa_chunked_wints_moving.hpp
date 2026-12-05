#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_WINTS_MOVING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_WINTS_MOVING_HPP

// SoAChunkedWinTS: tiles of SoAChunked particles over the patch's untiled fields (windows), each
//  tile pushed as SoAChunked's: doc/core/numerics/particles_synchronised_mover/moving/
//  particles_moving.md

#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/def_moving.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/soa_chunked_moving.hpp"

#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/logger.hpp"

namespace plamn::core
{

template<typename ModelAccessor, typename Interpolator>
struct MultiBorisBackend<LayoutMode::SoAChunkedWinTS, ModelAccessor, Interpolator>
    : public MultiBorisBackend<LayoutMode::SoAChunked, ModelAccessor, Interpolator>
{
    using Super        = MultiBorisBackend<LayoutMode::SoAChunked, ModelAccessor, Interpolator>;
    using MultiBoris_t = Super::MultiBoris_t;
    static_assert(Super::cpu, "SoAChunkedWinTS: host memory");

    // the entry points, each to this move_patch (the base's call its own)
    template<MultiBorisMode mode>
    static void move_pooled(MultiBoris_t& in, auto const& boxings)
    {
        damn::core::ThreadPool::INSTANCE().patch_exec(
            in.accessor.size(), [&](auto const i) { return in.accessor[i]; },
            [&](auto& view) { move_patch<mode>(in, view, boxings); });
    }

    template<MultiBorisMode mode>
    static void move_cpu_copy(auto& in, auto const& boxings, auto const i)
    {
        auto view = in.accessor[i];
        move_patch<mode>(in, view, boxings);
    }

    template<MultiBorisMode mode>
    static void move_rest(auto& in, auto const& boxings, auto const i)
    {
        auto view = in.accessor[i];
        move_patch<mode>(in, view, boxings);
    }

    // each tile's particles on lanes (SoAChunked's batched), with the patch's fields and layout
    template<MultiBorisMode mode>
    static void move_patch(auto& in, auto& view, auto const& boxings)
    {
        DAMN_LOG_SCOPE(3, "MultiBoris::chunked_wints::move_patch");
        auto [ions, em]    = view.args;
        auto const& layout = view.layout;
        auto const& boxing = boxings.at(view.patchID());
        auto const halfdt  = in.mesh(layout.dx, in.dt);

        for (auto& pop : ions)
        {
            double const coef1 = pop.charge() * (0.5 * in.dt / pop.mass());
            for (auto& tile : pop.domainParticles()())
                Super::template batched<ParticleType::Domain, mode>(tile(), pop, em, layout, boxing,
                                                                    halfdt, coef1);
            for (auto& tile : pop.levelGhostParticles()())
                Super::template batched<ParticleType::LevelGhost, mode>(tile(), pop, em, layout,
                                                                        boxing, halfdt, coef1);
        }
    }
};

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_WINTS_MOVING_HPP
