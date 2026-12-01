#ifndef PLAMN_CORE_DATA_PARTICLES_MUTATORS_TILED_ON_DEVICE_HPP
#define PLAMN_CORE_DATA_PARTICLES_MUTATORS_TILED_ON_DEVICE_HPP

// the tiled container's GPU_UNIFIED only operations: block per tile kernels

#include "plamn/core/data/particles/mutators/tiled.hpp" // IWYU pragma: keep
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/def.hpp"

#include "damn/core/data/tiles/tile_set.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/def/detail/thrust.hpp" // IWYU pragma: keep
#include "damn/core/exec/kernels.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/span.hpp"
#include "damn/core/operators.hpp"

#include "mkn/gpu.hpp"

#include <cstddef>
#include <format>
#include <vector>

namespace plamn::core
{

// block per tile operations on a GPU_UNIFIED tiled span: the block's threads stride the tile's
//  particles, registering gaps (atomics), then one thread swap-pops them
template<typename Span_t>
struct TileSetBlockDAO
{
    bool constexpr static ATOMIC = true;
    bool constexpr static GPU    = Span_t::alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
    using Op = damn::core::Operators<damn::core::default_span_size_t, ATOMIC, GPU>;

    // registers particle idx of tile tidx for removal
    static void gap(Span_t& ps, std::size_t const tidx, std::size_t const idx) DAMN_ALL
    {
        auto const k = Op{ps.gap_idx_[tidx]}.increment_return_old();
        DAMN_ASSERT(k < ps.gaps_[tidx].size());
        ps.gaps_[tidx][k] = idx;
    }

    // removes the registered particles of tile tidx: descending swap-pop, one thread
    static void remove_gaps(Span_t& ps, std::size_t const tidx) DAMN_ALL
    {
        auto& real = ps.tiles_[tidx]();
        auto& n    = ps.gap_idx_[tidx];
        auto& gaps = ps.gaps_[tidx];
        Span_t::sort(gaps.data(), gaps.data() + n);
        for (auto j = n; j-- > 0;)
        {
            auto const pidx = gaps[j];
            auto const last = real.size() - 1;
            if (pidx != last)
                real.assign(last, pidx);
            real.pop_back();
        }
        n = 0;
    }

    // block threads: registers every particle of tile tidx that pred selects
    template<typename Launcher>
    static void gap_if(Span_t& ps, std::size_t const tidx, auto const& pred) DAMN_ALL
    {
        auto& real = ps.tiles_[tidx]();
        for (std::size_t i = Launcher::thread_idx(); i < real.size(); i += Launcher::threads())
            if (pred(real[i]))
                gap(ps, tidx, i);
    }

    // block threads: counts, per dst tile, the particles of src tile tidx that pred selects
    template<typename Launcher>
    static void count_into(Span_t& src, Span_t& dst, std::size_t const tidx,
                           auto const& pred) DAMN_ALL
    {
        auto& real = src.tiles_[tidx]();
        for (std::size_t i = Launcher::thread_idx(); i < real.size(); i += Launcher::threads())
            if (pred(real[i]))
                Op{dst.add_into_[dst.tile_of(real[i].iCell())]}.increment_return_old();
    }

    // counts particle p against the dst tile owning its cell
    static void count_one(Span_t& dst, auto const& p) DAMN_ALL
    {
        DAMN_ASSERT(isIn(p, dst.ghost_box()));
        Op{dst.add_into_[dst.tile_of(p.iCell())]}.increment_return_old();
    }

    // appends particle p to the dst tile owning its cell, capacity reserved from count_one
    static void append_one(Span_t& dst, auto const& p) DAMN_ALL
    {
        auto& nparts = dst.tiles_[dst.tile_of(p.iCell())]();
        auto const npidx
            = CrossTileCopyDAO<Span_t>::next_index(nparts.size(), nparts.size_address());
        nparts[npidx] = p;
    }

    // block threads: appends every particle of src tile tidx that pred selects to the dst tile
    //  owning its cell (capacity reserved from count_into) and registers it for removal
    template<typename Launcher>
    static void move_if(Span_t& src, Span_t& dst, std::size_t const tidx, auto const& pred) DAMN_ALL
    {
        auto& real = src.tiles_[tidx]();
        for (std::size_t i = Launcher::thread_idx(); i < real.size(); i += Launcher::threads())
            if (pred(real[i]))
            {
                auto& nparts = dst.tiles_[dst.tile_of(real[i].iCell())]();
                auto const npidx
                    = CrossTileCopyDAO<Span_t>::next_index(nparts.size(), nparts.size_address());
                nparts.assign(real, i, npidx);
                gap(src, tidx, i);
            }
    }
};



template<typename Inner_t>
template<typename Pred>
void TileSetVector<Inner_t>::erase_if_on_device(std::vector<std::size_t> const& tiles,
                                                Pred const pred)
{
    static_assert(alloc_mode == damn::AllocatorMode::GPU_UNIFIED);
    if (tiles.empty())
        return;

#if DAMN_HAVE_MKN_GPU
    using Launcher = damn::core::gpu::BlockPerLauncher<true>;
    using DAO      = TileSetBlockDAO<Base>;

    reset_views();
    static thread_local damn::core::gpu::Vec_t<std::size_t> tidxs; // kept between launches
    tidxs.assign(tiles.begin(), tiles.end());
    auto const* const tp = tidxs.data();
    Base view            = *this;

    Launcher{tiles.size()}([=] DAMN_ALL() mutable {
        auto const ti = tp[Launcher::block_idx()];
        DAO::template gap_if<Launcher>(view, ti, pred);
        __syncthreads();
        if (Launcher::thread_idx() == 0)
            DAO::remove_gaps(view, ti);
    });

    for (auto const ti : tiles)
        tiles_[ti]().resize(tiles_[ti].span()().size());
    on_appended<ParticleType::Domain>();
#else
    throw std::runtime_error("TileSetVector::erase_if_on_device needs mkn.gpu");
#endif
}


template<typename Inner_t>
template<typename Pred>
void TileSetVector<Inner_t>::move_if_on_device(This& dst, std::vector<std::size_t> const& tiles,
                                               Pred const pred)
{
    static_assert(alloc_mode == damn::AllocatorMode::GPU_UNIFIED);
    if (tiles.empty())
        return;

#if DAMN_HAVE_MKN_GPU
    using Launcher = damn::core::gpu::BlockPerLauncher<true>;
    using DAO      = TileSetBlockDAO<Base>;

    static thread_local damn::core::gpu::Vec_t<std::size_t> tidxs; // kept between launches
    tidxs.assign(tiles.begin(), tiles.end());
    auto const* const tp = tidxs.data();

    reset_views();
    dst.reset_views();
    { // arrivals per dst tile, into dst.add_into_
        Base src_view = *this;
        Base dst_view = dst;
        Launcher{tiles.size()}([=] DAMN_ALL() mutable {
            DAO::template count_into<Launcher>(src_view, dst_view, tp[Launcher::block_idx()], pred);
        });
    }

    // dst vectors grow by their arrivals, dst views stay at the old sizes for the appends
    dst.reserve_arrivals();

    {
        Base src_view = *this;
        Base dst_view = dst;
        Launcher{tiles.size()}([=] DAMN_ALL() mutable {
            auto const ti = tp[Launcher::block_idx()];
            DAO::template move_if<Launcher>(src_view, dst_view, ti, pred);
            __syncthreads();
            if (Launcher::thread_idx() == 0)
                DAO::remove_gaps(src_view, ti);
        });
    }

    for (auto const ti : tiles)
        tiles_[ti]().resize(tiles_[ti].span()().size());
    on_appended<ParticleType::Domain>();
    dst.template on_appended<ParticleType::Domain>();
#else
    throw std::runtime_error("TileSetVector::move_if_on_device needs mkn.gpu");
#endif
}


template<typename Inner_t>
template<auto type>
void TileSetVector<Inner_t>::append_on_device(Particle_t const* const particles,
                                              std::size_t const n)
{
    static_assert(alloc_mode == damn::AllocatorMode::GPU_UNIFIED);
    if (n == 0)
        return;

#if DAMN_HAVE_MKN_GPU
    using DAO = TileSetBlockDAO<Base>;

    reset_views();
    { // arrivals per tile, into add_into_
        Base view = *this;
        damn::kernel::launch(
            n, [=] DAMN_ALL() mutable { DAO::count_one(view, particles[damn::kernel::idx()]); });
    }

    // vectors grow by their arrivals, views stay at the old sizes for the appends
    reserve_arrivals();

    {
        Base view = *this;
        damn::kernel::launch(
            n, [=] DAMN_ALL() mutable { DAO::append_one(view, particles[damn::kernel::idx()]); });
    }

    on_appended<type>();
#else
    throw std::runtime_error("TileSetVector::append_on_device needs mkn.gpu");
#endif
}

} // namespace plamn::core

#endif /* PLAMN_CORE_DATA_PARTICLES_MUTATORS_TILED_ON_DEVICE_HPP */
