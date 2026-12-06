#ifndef PLAMN_CORE_DATA_PARTICLES_APPENDING_DETAIL_SOA_CHUNKED_APPENDING
#define PLAMN_CORE_DATA_PARTICLES_APPENDING_DETAIL_SOA_CHUNKED_APPENDING

// SoAChunked from / to AoS (pack and refine staging) and itself, one particle at a time,
//  GPU_UNIFIED on the host. The destination's offsets are rebuilt by the caller's on_appended

#include "plamn/core/data/particles/appending/detail/def_appending.hpp" // IWYU pragma: keep
#include "plamn/core/data/particles/particles_def.hpp"

#include <cstddef>
#include <vector>

namespace plamn::core
{
template<auto src_layout_mde, auto src_alloc_mde, auto dst_layout_mde, auto dst_alloc_mde>
struct ParticlesAppender;

namespace detail
{
    // the slots (a chunked array's columns, gaps included)
    std::size_t slots_of(auto const& ps)
    {
        if constexpr (requires { ps.slots(); })
            return ps.slots();
        else
            return ps.size();
    }

    // fn(particle) per particle of src's slots [start, end): a chunked source's cell its chunk's
    template<typename Src>
        requires(Src::layout_mode == LayoutMode::SoAChunked)
    void for_each_appended(Src const& src, std::size_t const start, std::size_t const end,
                           auto&& fn)
    {
        src.for_each_slot([&](std::size_t const i, auto const& cell) {
            if (i >= start and i < end)
                fn(src.copy(i, cell));
        });
    }
    template<typename Src>
        requires(Src::layout_mode != LayoutMode::SoAChunked)
    void for_each_appended(Src const& src, std::size_t const start, std::size_t const end,
                           auto&& fn)
    {
        for (std::size_t i = start; i < end; ++i)
            fn(src[i]);
    }

    // each(fn) calls fn per particle: a chunked destination reserves their room first
    template<typename Dst>
        requires(Dst::layout_mode == LayoutMode::SoAChunked)
    void append_each(Dst& dst, auto&& each)
    {
        each([&](auto const& p) { dst.expect_arrival(p.iCell()); });
        dst.reserve_arrivals();
        each([&](auto const& p) { dst.append_reserved(p); });
    }
    template<typename Dst>
        requires(Dst::layout_mode != LayoutMode::SoAChunked)
    void append_each(Dst& dst, auto&& each)
    {
        each([&](auto const& p) { dst.emplace_back(p); });
    }
} // namespace detail

template<typename Src, typename Dst>
void append_soa_chunked(Src const& src, Dst& dst, std::size_t const start, std::size_t const end)
{
    // refine streams in small chunks on top of reserve_flat's average case estimate: an exact
    //  reserve per chunk reallocates and copies every column each time (quadratic, and on
    //  GPU_UNIFIED the memory pool grew to >24GB), so only grow when short, with headroom (the
    //  stream's, not the arrival room: particles_def.hpp's over_alloc)
    double constexpr static headroom = 1.05;
    if (auto const needed = detail::slots_of(dst) + end - start; needed > dst.capacity())
        dst.reserve(static_cast<std::size_t>(static_cast<double>(needed) * headroom));
    detail::append_each(dst, [&](auto&& fn) { detail::for_each_appended(src, start, end, fn); });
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

// into SoAChunkedWinTS: the range collected, then appended at once (each particle into the tile
//  owning its cell, the tiles' arrivals reserved together)
template<typename Src, typename Dst>
void append_soa_chunked_tiles(Src const& src, Dst& dst, std::size_t const start,
                              std::size_t const end)
{
    using Particle_t = Dst::Particle_t;
    static thread_local std::vector<Particle_t> particles; // the thread's: patches at once
    particles.clear();
    detail::for_each_appended(src, start, end, [&](auto const& p) { particles.push_back(p); });
    dst.append_all(particles);
}

template<auto src_alloc_mde, auto dst_alloc_mde>
struct ParticlesAppender<LayoutMode::AoS, src_alloc_mde, LayoutMode::SoAChunkedWinTS, dst_alloc_mde>
{
    template<auto type, typename Src, typename Dst>
    void operator()(Src const& src, Dst& dst)
    {
        append_soa_chunked_tiles(src, dst, start, end);
    }
    std::size_t const start;
    std::size_t const end;
};

template<auto src_alloc_mde, auto dst_alloc_mde>
struct ParticlesAppender<LayoutMode::AoSMapped, src_alloc_mde, LayoutMode::SoAChunkedWinTS,
                         dst_alloc_mde>
{
    template<auto type, typename Src, typename Dst>
    void operator()(Src const& src, Dst& dst)
    {
        append_soa_chunked_tiles(src, dst, start, end);
    }
    std::size_t const start;
    std::size_t const end;
};

} // namespace plamn::core

#endif /* PLAMN_CORE_DATA_PARTICLES_APPENDING_DETAIL_SOA_CHUNKED_APPENDING */
