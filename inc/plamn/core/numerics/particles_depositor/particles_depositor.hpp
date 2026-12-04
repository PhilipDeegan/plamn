#ifndef PLAMN_CORE_NUMERICS_PARTICLES_DEPOSITOR_PARTICLES_DEPOSITOR_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_DEPOSITOR_PARTICLES_DEPOSITOR_HPP

// deposits the moments (density, flux) of a level's ion populations from their particles, a
//  depositor per particle layout: doc/core/numerics/particles_depositor/particles_depositor.md

#include "plamn/core/numerics/interpolator/interpolating.hpp"
#include "plamn/core/numerics/moments/moments.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor_def.hpp"

#include <cstddef>
#include <stdexcept>
#include <tuple>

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

    // Domain: the domain particles. LevelGhost: the level ghosts split from the coarser level at
    //  both ends of its step, weighted linearly in time: the old by 1 - alpha, the new by alpha
    ParticlesDepositor& operator()(ParticleType const type, double const alpha = 0)
    {
        if (type == ParticleType::Domain)
            for_each_patch_([&](auto& ions, auto const& layout) {
                depositParticles<ParticleType::Domain>(ions, layout, Interpolating_t{});
            });
        else if (type == ParticleType::LevelGhost)
            for_each_patch_([&](auto& ions, auto const& layout) {
                Interpolating_t interpolate;
                for (auto& pop : ions)
                {
                    interpolate.template particleToMesh<ParticleType::LevelGhost>(
                        pop.levelGhostParticlesOld(), layout, pop.particleDensity(), pop.flux(),
                        1. - alpha);
                    if (alpha != 0)
                        interpolate.template particleToMesh<ParticleType::LevelGhost>(
                            pop.levelGhostParticlesNew(), layout, pop.particleDensity(), pop.flux(),
                            alpha);
                }
            });
        else
            throw std::invalid_argument{"ParticlesDepositor: Domain or LevelGhost particles"};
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
