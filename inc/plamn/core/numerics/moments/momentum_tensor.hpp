#ifndef PLAMN_CORE_NUMERICS_MOMENTS_MOMENTUM_TENSOR_HPP
#define PLAMN_CORE_NUMERICS_MOMENTS_MOMENTUM_TENSOR_HPP

#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/interpolator/interpolating.hpp"

#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace plamn::core
{
// adds the momentum tensor (times the mass) of pops' particles held by this patch into tensor:
//  the domain particles and the level ghosts, each held by one patch: at the coarser step's start
//  (levelGhostParticlesOld) weighted 1 - alpha, at its end (levelGhostParticlesNew) alpha.
//  alpha 0: the old ones only, as after a coarser step (its new ones swapped in)
template<std::size_t interp_order>
void deposit_momentum_tensor(auto& tensor, auto&& pops, auto const& layout, double const alpha = 0)
{
    auto constexpr dimension = std::remove_cvref_t<decltype(layout)>::dimension;
    MomentumTensorInterpolating<dimension, interp_order> interpolate;
    auto const deposit = [&]<ParticleType type>(auto const& pop, auto& particles,
                                                double const weight = 1) {
        if constexpr (requires {
                          interpolate.template particleToMesh<type>(particles, tensor, layout, 1.);
                      })
            interpolate.template particleToMesh<type>(particles, tensor, layout,
                                                      pop.mass() * weight);
        else
            throw std::runtime_error("plamn: the momentum tensor is not deposited for this "
                                     "particle layout");
    };
    for (auto& pop : pops)
    {
        deposit.template operator()<ParticleType::Domain>(pop, pop.domainParticles());
        if (alpha < 1)
            deposit.template operator()<ParticleType::LevelGhost>(pop, pop.levelGhostParticlesOld(),
                                                                  1 - alpha);
        if (alpha > 0)
            deposit.template operator()<ParticleType::LevelGhost>(pop, pop.levelGhostParticlesNew(),
                                                                  alpha);
    }
}

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_MOMENTS_MOMENTUM_TENSOR_HPP
