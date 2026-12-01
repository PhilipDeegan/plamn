#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_DEF_MOVERS_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_DEF_MOVERS_HPP

// what the movers share:
//  doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md

#include "plamn/core/numerics/interpolator/interpolating.hpp"
#include "plamn/core/numerics/moments/moments.hpp"

#include "damn/core/logger.hpp"

#include <cstddef>
#include <iterator>
#include <type_traits>
#include <utility>

namespace plamn::core
{

// the moments of a patch's domain particles, reset first, to be completed by the border sums: as
//  at level initialization, after mode all's push and the particle exchange, every particle on
//  the patch owning its cell (after the exchange: leavers deposited once, by their new patch)
template<std::size_t dim, std::size_t interp_order>
void deposit_domain(auto& ions, auto const& layout)
{
    DAMN_LOG_SCOPE(3, "ParticlesSynchronisedMover::depositDomain");
    using Pop_t       = std::decay_t<decltype(*std::begin(ions))>;
    using Particles_t = std::decay_t<decltype(std::declval<Pop_t&>().domainParticles())>;
    resetMoments(ions);
    depositParticles(ions, layout,
                     DepositInterpolating<dim, interp_order, Particles_t::alloc_mode>{},
                     DomainDeposit{}); // tiles too
}

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVERS_DEF_MOVERS_HPP
