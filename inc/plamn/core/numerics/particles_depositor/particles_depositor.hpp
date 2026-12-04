#ifndef PLAMN_CORE_NUMERICS_PARTICLES_DEPOSITOR_PARTICLES_DEPOSITOR_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_DEPOSITOR_PARTICLES_DEPOSITOR_HPP

// deposits the moments (density, flux) of a level's ion populations from their particles, a
//  depositor per particle layout: doc/core/numerics/particles_depositor/particles_depositor.md

#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/interpolator/interpolating.hpp"
#include "plamn/core/numerics/moments/moments.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor_def.hpp"

#include <cstddef>
#include <tuple>
#include <type_traits>

namespace plamn::core
{
// every layout: a patch at a time on the calling thread, through Interpolating. Construct, then
//  operator() deposits, join() waits (on the host, returning from operator() is done)
template<DepositorSpec spec, typename Accessor_t>
class ParticlesDepositor
{
    using Layout_t = Accessor_t::Layout_t;
    using Interpolating_t
        = DepositInterpolating<Layout_t::dimension, Layout_t::options.interp_order, spec.alloc>;

public:
    explicit ParticlesDepositor(Accessor_t& accessor_)
        : accessor{accessor_}
    {
    }

    // DomainDeposit: the domain particles; LevelGhostDeposit: the old level ghosts
    template<typename Tag>
        requires(std::is_same_v<Tag, DomainDeposit> or std::is_same_v<Tag, LevelGhostDeposit>)
    ParticlesDepositor& operator()(Tag const tag)
    {
        for_each_patch_([&](auto& ions, auto const& layout) {
            depositParticles(ions, layout, Interpolating_t{}, tag);
        });
        return *this;
    }

    ParticlesDepositor& operator()(LevelGhostsInTime const in_time)
    {
        for_each_patch_([&](auto& ions, auto const& layout) {
            Interpolating_t interpolate;
            for (auto& pop : ions)
            {
                interpolate(pop.levelGhostParticlesOld(), pop.particleDensity(), pop.flux(), layout,
                            1. - in_time.alpha);
                interpolate(pop.levelGhostParticlesNew(), pop.particleDensity(), pop.flux(), layout,
                            in_time.alpha);
            }
        });
        return *this;
    }

    ParticlesDepositor& join() { return *this; }

private:
    void for_each_patch_(auto&& fn)
    {
        for (std::size_t i = 0; i < accessor.size(); ++i)
        {
            auto view = accessor[i];
            fn(std::get<0>(view.args), view.layout);
        }
    }

    Accessor_t& accessor;
};

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_DEPOSITOR_PARTICLES_DEPOSITOR_HPP
