#ifndef PLAMN_CORE_DATA_PARTICLES_COMPARING_DETAIL_SOAVX_COMPARING
#define PLAMN_CORE_DATA_PARTICLES_COMPARING_DETAIL_SOAVX_COMPARING

#include "damn/core/memory/allocators.hpp"
#include "mkn/kul/float.hpp"
#include "mkn/kul/equality.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/data/particles/comparing/detail/def_comparing.hpp"

#include <cstddef>
#include <string>

namespace plamn::core
{
using enum LayoutMode;
using enum damn::AllocatorMode;


template<>
template<typename PS0, typename PS1>
mkn::kul::EqualityReport
ParticlesComparator<SoAVX, CPU, AoS, CPU>::operator()(PS0 const& /*ps0*/, PS1 const& /*ps1*/,
                                                      double const /*atol*/)
{
    return mkn::kul::EqualityReport{};
}
template<>
template<typename PS0, typename PS1>
mkn::kul::EqualityReport ParticlesComparator<AoS, CPU, SoAVX, CPU>::operator()(PS0 const& ps0,
                                                                               PS1 const& ps1,
                                                                               double const atol)
{
    return ParticlesComparator<SoAVX, CPU, AoS, CPU>{}(ps1, ps0, atol);
}


} // namespace plamn::core


#endif /* PLAMN_CORE_DATA_PARTICLES_COMPARING_DETAIL_SOAVX_COMPARING */
