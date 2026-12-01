#ifndef PLAMN_CORE_DATA_PARTICLES_APPENDING_DETAIL_SOA_CHUNKED_APPENDING
#define PLAMN_CORE_DATA_PARTICLES_APPENDING_DETAIL_SOA_CHUNKED_APPENDING

// SoAChunked from / to AoS (pack and refine staging) and itself, one particle at a time,
//  GPU_UNIFIED on the host. The destination's offsets are rebuilt by the caller's on_appended

#include "plamn/core/data/particles/appending/detail/def_appending.hpp" // IWYU pragma: keep
#include "plamn/core/data/particles/particles_def.hpp"

#include <cstddef>

namespace plamn::core
{
template<auto src_layout_mde, auto src_alloc_mde, auto dst_layout_mde, auto dst_alloc_mde>
struct ParticlesAppender;

template<typename Src, typename Dst>
void append_soa_chunked(Src const& src, Dst& dst, std::size_t const start, std::size_t const end)
{
    // refine streams in small chunks on top of reserve_flat's average case estimate: an exact
    //  reserve per chunk reallocates and copies every column each time (quadratic, and on
    //  GPU_UNIFIED the memory pool grew to >24GB), so only grow when short, with headroom (the
    //  stream's, not the arrival room: particles_def.hpp's over_alloc)
    double constexpr static headroom = 1.05;
    if (auto const needed = dst.size() + end - start; needed > dst.capacity())
        dst.reserve(static_cast<std::size_t>(static_cast<double>(needed) * headroom));
    auto const at = [&](std::size_t const i) -> decltype(auto) {
        if constexpr (is_soa(Src::layout_mode)) // columns: a copy, no particle reference
            return src.copy(i);
        else
            return src[i];
    };
    for (std::size_t i = start; i < end; ++i)
        dst.expect_arrival(at(i).iCell());
    dst.reserve_arrivals();
    for (std::size_t i = start; i < end; ++i)
        dst.append_reserved(at(i));
}

template<auto src_alloc_mde, auto dst_alloc_mde>
struct ParticlesAppender<LayoutMode::AoS, src_alloc_mde, LayoutMode::SoAChunked, dst_alloc_mde>
{
    template<auto type, typename Src, typename Dst>
    void operator()(Src const& src, Dst& dst)
    {
        append_soa_chunked(src, dst, start, end);
    }

    std::size_t const start;
    std::size_t const end;
};

template<auto src_alloc_mde, auto dst_alloc_mde> // AoSMapped is AoS + CellMap: same per particle
struct ParticlesAppender<LayoutMode::AoSMapped, src_alloc_mde, LayoutMode::SoAChunked,
                         dst_alloc_mde>
{
    template<auto type, typename Src, typename Dst>
    void operator()(Src const& src, Dst& dst)
    {
        append_soa_chunked(src, dst, start, end);
    }

    std::size_t const start;
    std::size_t const end;
};

template<auto src_alloc_mde, auto dst_alloc_mde>
struct ParticlesAppender<LayoutMode::SoAChunked, src_alloc_mde, LayoutMode::SoAChunked,
                         dst_alloc_mde>
{
    template<auto type, typename Src, typename Dst>
    void operator()(Src const& src, Dst& dst)
    {
        append_soa_chunked(src, dst, start, end);
    }

    std::size_t const start;
    std::size_t const end;
};

template<auto src_alloc_mde, auto dst_alloc_mde>
struct ParticlesAppender<LayoutMode::SoAChunked, src_alloc_mde, LayoutMode::AoS, dst_alloc_mde>
{
    template<auto type, typename Src, typename Dst>
    void operator()(Src const& src, Dst& dst)
    {
        append_soa_chunked(src, dst, start, end);
    }

    std::size_t const start;
    std::size_t const end;
};

} // namespace plamn::core

#endif /* PLAMN_CORE_DATA_PARTICLES_APPENDING_DETAIL_SOA_CHUNKED_APPENDING */
