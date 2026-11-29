// IWYU pragma: private, include "plamn/core/data/particles/converting/particles_converting.hpp"
#ifndef PLAMN_CORE_DATA_PARTICLES_CONVERTING_DETAIL_SOAVX_CONVERTING
#define PLAMN_CORE_DATA_PARTICLES_CONVERTING_DETAIL_SOAVX_CONVERTING

#include "damn/core/memory/allocators.hpp"
#include "mkn/kul/for.hpp"
#include "damn/core/memory/operators.hpp"
#include "plamn/core/data/particles/converting/particles_converting.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/data/particles/converting/detail/def_converting.hpp" // IWYU pragma: keep

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>

namespace plamn::core
{
using enum LayoutMode;
using enum damn::AllocatorMode;

template<>
template<typename Dst, typename Src, typename Layout>
Dst ParticlesConverter<SoAVX, CPU, AoS, CPU>::operator()( //
    Src const& src, Layout const& layout)
{
    auto out = make_particles<Dst>(layout);
    out.reserve(src.size());
    for (std::size_t i = 0; i < src.size(); ++i)
        out.emplace_back(src.copy(i));
    assert(src.size() == out.size());
    return out;
}


} // namespace plamn::core


#endif /* PLAMN_CORE_DATA_PARTICLES_CONVERTING_DETAIL_SOAVX_CONVERTING */
