#ifndef PLAMN_CORE_DATA_PARTICLES_MUTATORS_TILED_ON_HOST_HPP
#define PLAMN_CORE_DATA_PARTICLES_MUTATORS_TILED_ON_HOST_HPP

// the tiled container's definitions called from the host (DAMN_ALL ones on the device too)

#include "plamn/core/data/particles/mutators/tiled.hpp" // IWYU pragma: keep
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/def.hpp"

#include "damn/core/data/tiles/tile_set.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/def/detail/thrust.hpp" // IWYU pragma: keep
#include "damn/core/exec/kernels.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/span.hpp"
#include "damn/core/operators.hpp"
#include "damn/core/sys/monitoring.hpp"

#include "mkn/kul/for.hpp"
#include "mkn/kul/meta.hpp"
#include "mkn/kul/std/array.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <new>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core
{

template<typename Vector_t>
ParticlesTileVector<Vector_t>::ParticlesTileVector(
    damn::core::Box<std::int32_t, Super::dimension> const& box, std::size_t const ghost_cells)
    : Super{box}
    , storage_{make_tile_particles_(box, ghost_cells)}
{
    reset();
}

template<typename Vector_t>
ParticlesTileVector<Vector_t>::ParticlesTileVector(ParticlesTileVector const& that)
    : Super{that}
    , storage_{that.storage_}
{
    reset();
}

template<typename Vector_t>
ParticlesTileVector<Vector_t>::ParticlesTileVector(ParticlesTileVector&& that) noexcept
    : Super{that}
    , storage_{std::move(that.storage_)}
{
    reset();
}

template<typename Vector_t>
ParticlesTileVector<Vector_t>&
ParticlesTileVector<Vector_t>::operator=(ParticlesTileVector const& that)
{
    Super::operator=(that);
    storage_ = that.storage_;
    reset();
    return *this;
}

template<typename Vector_t>
ParticlesTileVector<Vector_t>&
ParticlesTileVector<Vector_t>::operator=(ParticlesTileVector&& that) noexcept
{
    Super::operator=(that);
    storage_ = std::move(that.storage_);
    reset();
    return *this;
}



template<typename Inner_t>
template<auto particle_type>
auto& TileSetSpan<Inner_t>::move_check(auto const& pt, std::size_t const idx, auto& particle)
    requires(!per_cell)
DAMN_ALL
{
    using enum ParticleType;
    static_assert(mkn::kul::any_in(particle_type, Domain, LevelGhost));
    auto const& newcell = particle.iCell();
    if constexpr (particle_type == LevelGhost)
        if (!isIn(newcell, ghost_box_))
            return *this;

    auto const dst = tile_of(newcell);
    if (dst == pt.tile)
        return *this;

    bool constexpr static ATOMIC = true;
    bool constexpr static GPU    = alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
    using Op                     = damn::core::Operators<SIZE_T, ATOMIC, GPU>;

    auto const nidx = Op{gap_idx_[pt.tile]}.increment_return_old();
    DAMN_ASSERT(nidx < gaps_[pt.tile].size());
    gaps_[pt.tile][nidx] = idx;
    Op{add_into_[dst]}.increment_return_old();

    return *this;
}


template<typename Inner_t>
template<auto type>
std::uint32_t TileSetSpan<Inner_t>::dst_tile(std::array<int, dim> const& cell,
                                             std::uint32_t const src) const DAMN_ALL
{
    if constexpr (type == ParticleType::LevelGhost)
        return isIn(cell, ghost_box_) ? tile_of(cell) : none();
    else
        return isIn(cell, box_) ? tile_of(cell) : src;
}


template<typename Inner_t>
template<auto particle_type>
auto& TileSetSpan<Inner_t>::move_check(auto const& pt, std::size_t const idx, auto& particle)
    requires(per_cell)
DAMN_ALL
{
    static_assert(mkn::kul::any_in(particle_type, ParticleType::Domain, ParticleType::LevelGhost));
    auto const& newcell = particle.iCell();
    if (mkn::kul::array_equals(newcell, pt.icell))
        return *this;

    tiles_[pt.tile]().register_leaver(pt.icell, idx);
    if (auto const dst = dst_tile<particle_type>(newcell, pt.tile); dst != none())
        tiles_[dst]().expect_arrival(newcell);
    return *this;
}


// the sync passes of one source tile: copy_in its leavers into their new tiles, then rm_left
template<typename Span_t>
struct CrossTileCopyDAO
{
    bool constexpr static ATOMIC = true;
    bool constexpr static GPU    = Span_t::alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
    using Op = damn::core::Operators<damn::core::default_span_size_t, ATOMIC, GPU>;

    Span_t& ps;
    std::size_t tidx;

    // per cell tiles: the arrays' own passes, the destination array resolved per leaver
    template<auto type>
    void copy_in()
        requires(Span_t::per_cell)
    DAMN_ALL
    {
        auto& src = ps.tiles_[tidx]();
        src.copy_out([&] DAMN_ALL(auto const& cell) -> std::decay_t<decltype(src)>* {
            auto const dst = ps.template dst_tile<type>(cell, static_cast<std::uint32_t>(tidx));
            return dst != ps.none() ? &ps.tiles_[dst]() : nullptr;
        });
    }
    template<auto type>
    void rm_left()
        requires(Span_t::per_cell)
    DAMN_ALL
    {
        ps.tiles_[tidx]().remove_registered();
    }

    template<auto type>
    void copy_in()
        requires(!Span_t::per_cell)
    DAMN_ALL
    {
        auto& real         = ps.tiles_[tidx]();
        auto const& n_gaps = ps.gap_idx_[tidx];
        auto& gaps         = ps.gaps_[tidx];
        auto& left         = ps.left_[tidx];
        Span_t::sort(gaps.data(), gaps.data() + n_gaps);
        for (std::size_t i = 0; i < n_gaps; ++i)
        {
            auto const& gidx = gaps[n_gaps - (1 + i)];
            auto const dst   = ps.tile_of(real.copy(gidx).iCell());
            DAMN_ASSERT(dst != tidx);
            auto& nparts     = ps.tiles_[dst]();
            auto const npidx = next_index(nparts.size(), nparts.size_address());
            nparts.assign(real, gidx, npidx);
            ++left;
        }
        DAMN_ASSERT(left == n_gaps);
    }

    // descending swap-pop: the indexes still to remove stay valid
    template<auto type>
    void rm_left()
        requires(!Span_t::per_cell)
    DAMN_ALL
    {
        auto& real       = ps.tiles_[tidx]();
        auto const& gaps = ps.gaps_[tidx];
        auto& left       = ps.left_[tidx];
        auto& gaps_size  = ps.gap_idx_[tidx];
        while (left)
        {
            auto const rsize = real.size();
            auto const& pidx = gaps[gaps_size - 1];
            if (pidx != rsize - 1)
                real.assign(rsize - 1, pidx);
            real.pop_back();
            --gaps_size;
            --left;
        }
        DAMN_ASSERT(gaps_size == 0);
    }

    // a slot in a tile written by several sources: compare and swap on its size
    auto static next_index(auto npidx, auto const size_address) DAMN_ALL
    {
        while (true)
        {
            auto const old = Op::compare_and_swap(size_address, npidx, npidx + 1);
            if (npidx == old)
                return npidx;
            ++npidx;
        }
    }
};


template<typename Inner_t>
template<auto type, typename... Args>
void TileSetSpan<Inner_t>::sync(Args&&... args) DAMN_ALL
{
    DAMN_LOG_SCOPE(3, "TileSetSpan::sync");
    using DAO = CrossTileCopyDAO<TileSetSpan>;

    if constexpr (alloc_mode == damn::AllocatorMode::CPU)
    {
        for (std::size_t tidx = 0; tidx < tiles_.size(); ++tidx)
            DAO{*this, tidx}.template copy_in<type>();
        for (std::size_t tidx = 0; tidx < tiles_.size(); ++tidx)
            DAO{*this, tidx}.template rm_left<type>();
    }
    else if constexpr (alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
    {
        if (!DAMN_HAVE_MKN_GPU)
            throw std::runtime_error("no gpu impl");

        // two launches on the stream: every tile's appends must land before any tile swap-pops
        //  its leavers, which can move a just appended particle. __syncthreads between the
        //  passes only orders one block, tiles span several
        DAMN_WITH_MKN_GPU({
            auto view         = *this;
            auto const launch = [&](auto&& fn) {
                if constexpr (sizeof...(args) == 0)
                    damn::kernel::launch(tiles_.size(), fn);
                else
                {
                    auto const& [stream] = std::forward_as_tuple(args...);
                    damn::kernel::launch(stream, tiles_.size(), fn);
                }
            };
            launch([=] DAMN_ALL() mutable {
                DAO{view, damn::kernel::idx()}.template copy_in<type>();
            });
            launch([=] DAMN_ALL() mutable {
                DAO{view, damn::kernel::idx()}.template rm_left<type>();
            });
        })
    }
    else
        throw std::runtime_error(__func__);
}



template<typename Inner_t>
TileSetVector<Inner_t>::TileSetVector(box_t const& box, auto const ghost_cells,
                                      damn::core::TilingSpec const& tiling)
    : tiles_{box, static_cast<std::size_t>(ghost_cells), tiling,
             static_cast<std::size_t>(ghost_cells)}
    , gaps_v_(tiles_.size())
    , gap_spans_(tiles_.size())
    , gap_idx_v_(tiles_.size())
    , add_into_v_(tiles_.size())
    , left_v_(tiles_.size())
{
    this->ghost_cells_ = static_cast<std::size_t>(ghost_cells);
    this->box_         = box;
    this->ghost_box_   = damn::core::grow(box, static_cast<int>(ghost_cells));
    for (std::size_t i = 0; i < tiles_.size(); ++i)
        tiles_[i].idx_ = static_cast<std::uint32_t>(i);
    damn::core::TileSet<Tile_t, alloc_mode>::build_links(tiles_);
    zero_counters();
    on_appended();
}

template<typename Inner_t>
TileSetVector<Inner_t>::TileSetVector(TileSetVector const& that)
    : Base{that}
    , tiles_{that.tiles_}
    , gaps_v_(tiles_.size())
    , gap_spans_(tiles_.size())
    , gap_idx_v_(tiles_.size())
    , add_into_v_(tiles_.size())
    , left_v_(tiles_.size())
{
    clusters = that.clusters;
    damn::core::TileSet<Tile_t, alloc_mode>::build_links(tiles_);
    zero_counters();
    on_appended();
}

template<typename Inner_t>
TileSetVector<Inner_t>::TileSetVector(TileSetVector&& that) noexcept
    : Base{that}
    , tiles_{std::move(that.tiles_)}
    , gaps_v_{std::move(that.gaps_v_)}
    , gap_spans_{std::move(that.gap_spans_)}
    , gap_idx_v_{std::move(that.gap_idx_v_)}
    , add_into_v_{std::move(that.add_into_v_)}
    , left_v_{std::move(that.left_v_)}
{
    clusters      = that.clusters;
    device_items_ = std::move(that.device_items_);
    on_appended();
}

// not = default: the base's views would point at that's storage
template<typename Inner_t>
TileSetVector<Inner_t>& TileSetVector<Inner_t>::operator=(TileSetVector const& that)
{
    if (this != &that)
    {
        this->~TileSetVector();
        new (this) TileSetVector(that);
    }
    return *this;
}

template<typename Inner_t>
TileSetVector<Inner_t>& TileSetVector<Inner_t>::operator=(TileSetVector&& that) noexcept
{
    if (this != &that)
    {
        this->~TileSetVector();
        new (this) TileSetVector(std::move(that));
    }
    return *this;
}


template<typename Inner_t>
void TileSetVector<Inner_t>::emplace_back(Particle_t const& p)
{
    auto* const tile = tiles_.at(damn::core::Point<int, dim>{p.iCell()});
    assert(tile);
    (*tile)().emplace_back(p);
    ++size_;
}


template<typename Inner_t>
void TileSetVector<Inner_t>::reset_views()
{
    for (std::size_t i = 0; i < tiles_.size(); ++i)
    {
        grow_gaps_(i);
        tiles_[i].reset();
    }

    Base::tiles_    = tiles_.as([](auto&&... args) {
        auto&& [box, tiles, n_tiles, cells, cells_shape] = std::forward_as_tuple(args...);
        return typename Base::Tiles_t{
            box, tiles, n_tiles, reinterpret_cast<typename Base::Tile_vt**>(cells), cells_shape};
    });
    this->gaps_     = damn::core::make_span(gap_spans_);
    this->gap_idx_  = damn::core::make_span(gap_idx_v_);
    this->add_into_ = damn::core::make_span(add_into_v_);
    this->left_     = damn::core::make_span(left_v_);
}


template<typename Inner_t>
void TileSetVector<Inner_t>::zero_counters()
{
    for (std::size_t i = 0; i < tiles_.size(); ++i)
        gap_idx_v_[i] = add_into_v_[i] = left_v_[i] = 0;
}


template<typename Inner_t>
template<auto type>
void TileSetVector<Inner_t>::on_appended()
{
    static_assert(mkn::kul::all_are<ParticleType>(type));
    static_assert(type != ParticleType::All);
    DAMN_LOG_SCOPE(3, "TileSetVector::on_appended");

    size_ = 0;
    for (auto& tile : tiles_)
    {
        size_ += tile().size();
        tile_appended_<type>(tile());
    }

    reset_views();
}


template<typename Inner_t>
bool TileSetVector<Inner_t>::sorted() const
    requires(chunked)
{
    for (auto const& tile : tiles_)
        if (!tile().sorted())
            return false;
    return true;
}

template<typename Inner_t>
void TileSetVector<Inner_t>::sort()
    requires(chunked)
{
    for (auto& tile : tiles_)
        tile().sort();
    on_appended();
}

template<typename Inner_t>
bool TileSetVector<Inner_t>::has_slack() const
    requires(chunked)
{
    for (auto const& tile : tiles_)
        if (!tile().has_slack())
            return false;
    return true;
}

template<typename Inner_t>
void TileSetVector<Inner_t>::set_slack(double const fraction, box_t const& domain,
                                       double const border)
    requires(chunked)
{
    // a tile's particles cross its own edges: its box is its gaps' domain (its edges weighted),
    //  and its halo in the patch, where its crossers stay until the settle, gets gaps too: most
    //  in the first layer, fewer in the second (a halo as wide as the particle ghost width)
    using Halo_t = typename Inner_t::SlackHalo;
    for (std::size_t t = 0; t < tiles_.size(); ++t)
        if (auto const own = core_(t) * domain)
            tiles_[t]().set_slack(fraction, *own, border, Halo_t{domain, {1., .4}});
}

template<typename Inner_t>
void TileSetVector<Inner_t>::set_ghost_slack(double const fraction, box_t const& domain,
                                             double const border)
    requires(chunked)
{
    for (auto& tile : tiles_)
        tile().set_ghost_slack(fraction, domain, border);
}

template<typename Inner_t>
void TileSetVector<Inner_t>::compact()
    requires(chunked)
{
    for (auto& tile : tiles_)
        tile().compact();
    on_appended();
}

template<typename Inner_t>
void TileSetVector<Inner_t>::begin_crossers()
    requires(chunked)
{
    for (auto& tile : tiles_)
        tile().begin_crossers();
}

template<typename Inner_t>
bool TileSetVector<Inner_t>::resettle(auto const& keep, auto&& leave)
    requires(chunked)
{
    DAMN_LOG_SCOPE(3, "TileSetVector::resettle");
    // per tile, the kept ones beyond every halo (rare: a push moves a particle a cell at most)
    static thread_local std::vector<std::vector<Particle_t>> further;
    further.resize(tiles_.size());
    for (auto& arrivals : further)
        arrivals.clear();
    bool laid_out = false;
    for (std::size_t t = 0; t < tiles_.size(); ++t)
        laid_out
            = resettle_tile(t, keep, leave,
                            [&](auto const& p) { further[this->tile_of(p.iCell())].push_back(p); })
              or laid_out;
    for (std::size_t t = 0; t < tiles_.size(); ++t)
        expect_from_halos(t);
    for (std::size_t t = 0; t < tiles_.size(); ++t)
        take_from_halos(t);
    for (std::size_t t = 0; t < tiles_.size(); ++t)
        clear_halos(t);
    for (std::size_t t = 0; t < tiles_.size(); ++t)
        tiles_[t]().append_all(further[t]);
    on_appended();
    return laid_out;
}

template<typename Inner_t>
bool TileSetVector<Inner_t>::resettle_tile(std::size_t const t, auto const& keep, auto&& leave,
                                           auto&& further)
    requires(chunked)
{
    auto& tile       = tiles_[t]();
    auto const shell = tile.shell();
    // not kept here: kept but beyond the shell (further), or not kept at all (leave)
    return tile.resettle(
        [&](auto const& cell) {
            return keep(cell) and isIn(damn::core::Point<int, dim>{cell}, shell);
        },
        [&](auto const& p) {
            if (keep(p.iCell()))
                further(p);
            else
                leave(p);
        });
}

template<typename Inner_t>
void TileSetVector<Inner_t>::adopt(TileSetVector& src, box_t const& box)
    requires(chunked)
{
    DAMN_LOG_SCOPE(3, "TileSetVector::adopt");
    auto const shared = [&](box_t const& a, box_t const& b) -> std::size_t {
        if (auto const ab = a * b)
            if (auto const in = *ab * box)
                return in->size();
        return 0;
    };
    // per tile here, the particles of box arriving from beyond its array (the thread's scratch)
    static thread_local std::vector<std::vector<Particle_t>> into;
    into.resize(tiles_.size());
    for (auto& arrivals : into)
        arrivals.clear();
    auto const route = [&](auto const& p) {
        if (isIn(damn::core::Point<int, dim>{p.iCell()}, box))
            into[this->tile_of(p.iCell())].push_back(p);
    };
    std::vector<bool> reused(src.tiles_.size(), false);
    for (std::size_t t = 0; t < tiles_.size(); ++t)
    {
        if (tiles_[t]().size() > 0)
            continue; // particles from another old patch already: appended to, not replaced
        std::size_t best = src.tiles_.size(), most = 0;
        for (std::size_t o = 0; o < src.tiles_.size(); ++o)
            if (auto const n = shared(core_(t), src.core_(o)); !reused[o] and n > most)
                best = o, most = n;
        if (best == src.tiles_.size())
            continue;
        reused[best]    = true;
        auto& tile      = tiles_[t]();
        auto const mine = tile.box();            // this tile's array's, swapped away below
        auto const gaps = tile.slack_settings(); // its own, not the old tile's
        std::swap(tile, src.tiles_[best]());
        tile.set_slack(gaps);
        tile.rebox(mine, route);
        // its cells out of box: other old patches' (their transfers bring them)
        damn::core::for_each_point(tile.shell(), [&](auto const& cell) {
            if (!isIn(damn::core::Point<int, dim>{cell}, box))
                tile.clear_chunk(cell);
        });
    }
    for (std::size_t o = 0; o < src.tiles_.size(); ++o)
        if (!reused[o] and src.tiles_[o]().size() > 0)
            src.tiles_[o]().for_each_particle(route);
    for (std::size_t t = 0; t < tiles_.size(); ++t)
        tiles_[t]().append_all(into[t]);
    for (std::size_t t = 0; t < tiles_.size(); ++t)
        expect_from_halos(t);
    for (std::size_t t = 0; t < tiles_.size(); ++t)
        take_from_halos(t);
    for (std::size_t t = 0; t < tiles_.size(); ++t)
        clear_halos(t);
    on_appended();
}

template<typename Inner_t>
void TileSetVector<Inner_t>::expect_from_halos(std::size_t const t)
    requires(chunked)
{
    auto& tile    = tiles_[t]();
    bool expected = false;
    for (std::size_t n = 0; n < tiles_.size(); ++n)
        if (n != t)
            if (auto const cells = core_(t) * tiles_[n]().shell())
                damn::core::for_each_point(*cells, [&](auto const& cell) {
                    if (auto const k = tiles_[n]().chunk_size(cell))
                        tile.expect_arrivals(cell, k), expected = true;
                });
    if (expected)
        tile.reserve_arrivals();
}

template<typename Inner_t>
void TileSetVector<Inner_t>::take_from_halos(std::size_t const t)
    requires(chunked)
{
    auto& tile = tiles_[t]();
    for (std::size_t n = 0; n < tiles_.size(); ++n)
        if (n != t)
            if (auto const cells = core_(t) * tiles_[n]().shell())
                damn::core::for_each_point(
                    *cells, [&](auto const& cell) { tile.take_chunk(tiles_[n](), cell); });
}

template<typename Inner_t>
void TileSetVector<Inner_t>::clear_halos(std::size_t const t)
    requires(chunked)
{
    // the halo's cells in the box (their owners took them); outside it, the ghost layer's stay
    auto& tile       = tiles_[t]();
    auto const owned = core_(t);
    if (auto const cells = tile.shell() * this->box_)
        damn::core::for_each_point(*cells, [&](auto const& cell) {
            if (!isIn(damn::core::Point<int, dim>{cell}, owned))
                tile.clear_chunk(cell);
        });
}

template<typename Inner_t>
void TileSetVector<Inner_t>::append_all(auto const& particles)
    requires(chunked)
{
    static thread_local std::vector<std::vector<Particle_t>> into;
    into.resize(tiles_.size());
    for (auto& arrivals : into)
        arrivals.clear();
    for (auto const& p : particles)
        into[this->tile_of(p.iCell())].push_back(p);
    for (std::size_t i = 0; i < tiles_.size(); ++i)
        tiles_[i]().append_all(into[i]);
    on_appended();
}


template<typename Inner_t>
void TileSetVector<Inner_t>::grow_gaps_(std::size_t const i)
    requires(!per_cell)
{
    if constexpr (chunked) // their chunks take the leavers: no leaver lists
        return;
    auto& real = tiles_[i]();
    auto& gaps = gaps_v_[i];
    if (gaps.size() < real.size())
    {
        if (real.capacity() > gaps.capacity())
            damn::core::MemoryMonitoring::LOG(__PRETTY_FUNCTION__);
        gaps.reserve(real.capacity(), false);
        gaps.resize(real.size(), false);
    }
    gap_spans_[i] = damn::core::make_span(gaps);
}

template<typename Inner_t>
void TileSetVector<Inner_t>::grow_gaps_(std::size_t const i)
    requires(per_cell)
{
    tiles_[i]().grow_gaps();
    tiles_[i]().reset_views(); // its cells' spans, before the tile's span is re-pointed
}


template<typename Inner_t>
void TileSetVector<Inner_t>::reserve_arrivals()
    requires(per_cell)
{
    DAMN_LOG_SCOPE(3, "TileSetVector::reserve_arrivals");
    for (auto& tile : tiles_)
    {
        tile().reserve_arrivals();
        tile.reset();
    }
}

template<typename Inner_t>
void TileSetVector<Inner_t>::reserve_arrivals()
    requires(!per_cell)
{
    DAMN_LOG_SCOPE(3, "TileSetVector::reserve_arrivals");

    reset_views();
    for (std::size_t i = 0; i < tiles_.size(); ++i)
    {
        auto& tile           = tiles_[i];
        auto& real           = tile();
        auto const old_size  = real.size();
        auto const arrivals  = add_into_v_[i];
        auto const departing = gap_idx_v_[i];
        real.reserve(old_size + arrivals); // the copies land before the leavers are removed
        real.resize(old_size + arrivals - departing);
        tile.reset();
        tile.span()().resize(old_size);
        add_into_v_[i] = 0;
    }
}


template<typename Inner_t>
template<auto type>
void TileSetVector<Inner_t>::on_moved(auto&&... args)
    requires(!mapped and !chunked)
{
    reserve_arrivals();
    Base::template sync<type>(args...);
    on_appended<type>();
}


template<typename Inner_t>
template<auto type>
void TileSetVector<Inner_t>::on_moved()
    requires(chunked)
{
    for (auto& tile : tiles_)
        tile().template on_moved<type>();
    on_appended<type>();
}


template<typename Inner_t>
void TileSetVector<Inner_t>::clear()
{
    for (auto& tile : tiles_)
        tile().clear();
    zero_counters();
    size_ = 0;
    reset_views();
}

template<typename Inner_t>
void TileSetVector<Inner_t>::empty_in_place()
{
    for (auto& tile : tiles_)
        if constexpr (requires { tile().empty_in_place(); })
            tile().empty_in_place();
        else
            tile().clear();
    zero_counters();
    size_ = 0;
    reset_views();
}



template<typename Inner_t>
template<auto particle_type>
void TileSetVector<Inner_t>::move_check_(auto const& pt, std::size_t const idx, auto& particle)
    requires(mapped)
{
    static_assert(alloc_mode == damn::AllocatorMode::CPU, "AoSCMTS is CPU only");
    using enum ParticleType;
    static_assert(mkn::kul::any_in(particle_type, Domain, LevelGhost));

    auto const& newcell = particle.iCell();
    if (mkn::kul::array_equals(newcell, pt.icell))
        return;

    auto& ps = tiles_[pt.tile]();
    ps.map(pt.icell).remove(idx);

    // Domain: leaving the patch box it stays in its tile's ghost layer. LevelGhost: out of the
    //  ghost box it has no tile, removed in on_moved
    bool leaves = false;
    if constexpr (particle_type == LevelGhost)
        leaves = !isIn(newcell, this->ghost_box_) or this->tile_of(newcell) != pt.tile;
    else
        leaves = isIn(newcell, this->box_) and this->tile_of(newcell) != pt.tile;

    if (leaves)
        gaps_v_[pt.tile][gap_idx_v_[pt.tile]++] = idx;
    else
        ps.map(newcell).add(idx);
}


template<typename Inner_t>
void TileSetVector<Inner_t>::swap_pop_(auto& ps, std::size_t const idx)
    requires(mapped)
{
    // the last particle is mapped at its cell: remapped to its new index
    auto const last = ps.size() - 1;
    if (idx != last)
    {
        ps.map(ps[last].iCell()).updateIndex(last, idx);
        ps.assign(last, idx);
    }
    ps.pop_back();
}


template<typename Inner_t>
template<auto type>
void TileSetVector<Inner_t>::on_moved()
    requires(mapped)
{
    DAMN_LOG_SCOPE(3, "TileSetVector::on_moved(mapped)");

    for (std::size_t ti = 0; ti < tiles_.size(); ++ti)
    {
        auto& src = tiles_[ti]();
        for (std::size_t k = 0; k < gap_idx_v_[ti]; ++k)
        {
            auto const p = src[gaps_v_[ti][k]]; // a copy: the destination may reallocate
            if (isIn(p.iCell(), this->ghost_box_))
                tiles_[this->tile_of(p.iCell())]().emplace_back(p); // maps it
        }
    }

    // descending: the indexes still to remove stay valid, the last particle is never one of them
    for (std::size_t ti = 0; ti < tiles_.size(); ++ti)
    {
        auto& gaps   = gaps_v_[ti];
        auto const n = gap_idx_v_[ti];
        std::sort(gaps.data(), gaps.data() + n, std::greater<>());
        for (std::size_t k = 0; k < n; ++k)
            swap_pop_(tiles_[ti](), gaps[k]);
        gap_idx_v_[ti] = 0;
    }

    on_appended<type>();
}


template<typename Inner_t>
void TileSetVector<Inner_t>::erase_if(auto&& pred, auto&& on_erase)
    requires(mapped)
{
    for (auto& tile : tiles_)
    {
        auto& ps = tile();
        for (std::size_t i = ps.size(); i-- > 0;) // the last was already checked and kept
        {
            if (!pred(ps[i]))
                continue;
            on_erase(ps[i]);
            ps.map(ps[i].iCell()).remove(i);
            swap_pop_(ps, i);
        }
    }
    on_appended();
}


template<typename Inner_t>
void TileSetVector<Inner_t>::erase_in_tile(std::size_t const ti, std::vector<std::size_t>& idxs)
    requires(mapped)
{
    auto& ps = tiles_[ti]();
    std::sort(idxs.begin(), idxs.end(), std::greater<>());
    for (auto const i : idxs)
    {
        ps.map(ps[i].iCell()).remove(i);
        swap_pop_(ps, i);
    }
}


template<typename Inner_t>
MKN_KUL_FN_SIG_RET bool TileSetVector<Inner_t>::is_consistent() const
    requires(mapped)
{
    std::size_t n = 0;
    for (auto const& tile : tiles_)
    {
        if (!tile().is_consistent())
            return false;
        n += tile().size();
    }
    return n == size_;
}


template<typename Inner_t>
MKN_KUL_FN_SIG_RET bool TileSetVector<Inner_t>::is_consistent() const
    requires(per_cell)
{
    std::size_t n = 0;
    for (auto const& tile : tiles_)
    {
        auto const& pc = tile();
        bool valid     = true;
        damn::core::for_each_point(pc.local_box(), [&](auto const& cell) {
            for (auto const& p : pc(cell.toArray()))
                if (pc.local_cell(p.iCell()) != cell.toArray())
                    valid = false;
        });
        if (!valid)
            return false;
        n += pc.size();
    }
    return n == size_;
}


template<typename Super>
void TileSetParticles<Super>::check() const
    requires(!Super::per_cell)
{
    if constexpr (storage_mode == StorageMode::VECTOR)
        for (std::size_t i = 0; i < (*this)().size(); ++i)
        {
            assert(this->gap_idx_[i] == 0);
            assert(this->left_[i] == 0);
            assert(this->gaps_[i].size() >= (*this)()[i]().size());
        }
}

} // namespace plamn::core

#endif /* PLAMN_CORE_DATA_PARTICLES_MUTATORS_TILED_ON_HOST_HPP */
