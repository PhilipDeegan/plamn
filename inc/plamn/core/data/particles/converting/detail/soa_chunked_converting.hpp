// IWYU pragma: private, include "plamn/core/data/particles/converting/particles_converting.hpp"
#ifndef PLAMN_CORE_DATA_PARTICLES_CONVERTING_DETAIL_SOA_CHUNKED_CONVERTING
#define PLAMN_CORE_DATA_PARTICLES_CONVERTING_DETAIL_SOA_CHUNKED_CONVERTING

// SoAChunked (SoA sorted by cell, per cell offsets, see mutators/chunked/soa.hpp), CPU:
//
//   from it   cell by cell through its offsets (the layout's order), a range at a time; while
//             its offsets are stale (a change since the last sort()) in memory order instead
//   into it   appended, then sort(): the result's offsets are valid
//
// the generic converter would read it in memory order (its thrust iterators), not the layout's,
// and leave it unsorted when writing it

#include "plamn/core/data/particles/converting/detail/def_converting.hpp" // IWYU pragma: keep
#include "plamn/core/data/particles/converting/particles_converting.hpp"
#include "plamn/core/data/particles/particles_def.hpp"

#include "damn/core/memory/allocators.hpp"

#include <cassert>
#include <cstddef>

namespace plamn::core
{
using enum LayoutMode;
using enum damn::AllocatorMode;

namespace detail
{
    template<typename Dst, typename Src>
    void soa_chunked_into(Src const& src, Dst& out)
    {
        out.reserve(out.size() + src.size());
        if (!src.sorted())
        {
            for (std::size_t i = 0; i < src.size(); ++i)
                if (src.weight()[i] != 0) // not a gap
                    out.emplace_back(src.copy(i));
            return;
        }
        src.for_each_range(src.shell(), [&](auto const start, auto const size) {
            for (std::size_t i = start; i < start + size; ++i)
                out.emplace_back(src.copy(i));
        });
    }

    template<typename Dst, typename Src, typename Layout>
    Dst into_soa_chunked(Src const& src, Layout const& layout)
    {
        auto out = make_particles<Dst>(layout);
        out.reserve(src.size());
        for (auto const& p : src)
            out.emplace_back(p);
        out.sort();
        return out;
    }
} // namespace detail


template<>
template<typename Dst, typename Src, typename Layout>
Dst ParticlesConverter<SoAChunked, CPU, AoS, CPU>::operator()( //
    Src const& src, Layout const& layout)
{
    auto out = make_particles<Dst>(layout);
    detail::soa_chunked_into(src, out);
    assert(!src.sorted() or src.nbr_particles() == out.size()); // all in the chunks' shell
    return out;
}

template<>
template<typename Dst, typename Src, typename Layout>
Dst ParticlesConverter<AoS, CPU, SoAChunked, CPU>::operator()( //
    Src const& src, Layout const& layout)
{
    return detail::into_soa_chunked<Dst>(src, layout);
}

template<>
template<typename Dst, typename Src, typename Layout>
Dst ParticlesConverter<AoSMapped, CPU, SoAChunked, CPU>::operator()( //
    Src const& src, Layout const& layout)
{
    return detail::into_soa_chunked<Dst>(src, layout);
}

} // namespace plamn::core

#endif /* PLAMN_CORE_DATA_PARTICLES_CONVERTING_DETAIL_SOA_CHUNKED_CONVERTING */
