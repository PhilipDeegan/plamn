#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_MOVING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_MOVING_HPP

// MultiBorisBackend<SoA>: AoS's steps:
//  doc/core/numerics/particles_synchronised_mover/moving/particles_moving.md

#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/def_moving.hpp"

#if defined(MKN_WITH_MKN_AVX) // the AoS4SoAChunked staging
#include "plamn/core/data/particles/aos_transpose.hpp"
#endif

namespace plamn::core
{
template<LayoutMode layout, typename ModelAccessor, typename Interpolator>
struct MultiBorisBackend;

// SoA: untiled and untracked like AoS (leavers are sorted / partitioned out after the
//  push), so the AoS backend, which branches where SoA can't be pushed in place
template<typename ModelAccessor, typename Interpolator>
struct MultiBorisBackend<LayoutMode::SoA, ModelAccessor, Interpolator>
    : public MultiBorisBackend<LayoutMode::AoS, ModelAccessor, Interpolator>
{
};

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_MOVING_HPP
