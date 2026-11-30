#ifndef PLAMN_CORE_DATA_PARTICLES_ARRAYS_PARTICLES_TILED_HPP
#define PLAMN_CORE_DATA_PARTICLES_ARRAYS_PARTICLES_TILED_HPP

#include "damn/core/math/sort.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/thrust.hpp" // IWYU pragma: keep
#include "damn/core/operators.hpp"
#include "damn/core/vector.hpp"
#include "damn/core/data/tiles/tile_set.hpp"
#include "damn/core/memory/span.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/sys/monitoring.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"
#include "mkn/kul/std/array.hpp"
#include "mkn/kul/meta.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "mkn/gpu.hpp"
#include "mkn/kul/for.hpp"
#include "damn/core/geometry/box_spans.hpp"

#include <cassert>
#include <algorithm>
#include <functional>
#include <tuple>
#include <stdexcept>
#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>
#include <format>

// tiled particles (AoSTS, SoATS, AoSCMTS, AoSPCTS): doc/core/data/particles/tile_set.md

namespace plamn::core
{

template<auto opts>
class Particles;


// what kernels see of a tile: its box, index and the span of its particles
template<typename Span_t>
class ParticlesTileSpan : public damn::core::Box<std::int32_t, Span_t::dimension>
{
    using Super = damn::core::Box<std::int32_t, Span_t::dimension>;

public:
    auto static constexpr dimension = Span_t::dimension;

    auto& operator()() DAMN_ALL { return particles_; }
    auto& operator()() const DAMN_ALL { return particles_; }
    Super& operator*() DAMN_ALL { return *this; }
    Super const& operator*() const DAMN_ALL { return *this; }

    MKN_KUL_FN_SIG_RET auto idx() const DAMN_ALL { return idx_; }

    auto& link(std::size_t const i) { return links_[i]; }
    auto& links() { return links_; }
    auto& links() const { return links_; }

protected:
    ParticlesTileSpan(Super const& box)
        : Super{box}
    {
    }

    Span_t particles_{};
    std::uint32_t idx_                       = 0;
    std::array<ParticlesTileSpan*, 7> links_ = mkn::kul::ConstArray<ParticlesTileSpan*, 7>(nullptr);
};


// owns the particles its span base points at: reset() after the storage moved
template<typename Vector_t>
class ParticlesTileVector : public ParticlesTileSpan<typename Vector_t::view_t>
{
    using Super = ParticlesTileSpan<typename Vector_t::view_t>;

    template<typename>
    friend class TileSetVector;

public:
    using span_type = Super;

    ParticlesTileVector(damn::core::Box<std::int32_t, Super::dimension> const& box,
                        std::size_t const ghost_cells);

    ParticlesTileVector(ParticlesTileVector const& that);
    ParticlesTileVector(ParticlesTileVector&& that) noexcept;
    ParticlesTileVector& operator=(ParticlesTileVector const& that);
    ParticlesTileVector& operator=(ParticlesTileVector&& that) noexcept;

    auto& operator()() { return storage_; }
    auto& operator()() const { return storage_; }

    Super& span() DAMN_ALL { return *this; }
    Super const& span() const DAMN_ALL { return *this; }

    void reset() { Super::particles_.reset(storage_); }

private:
    Vector_t storage_;
};


// the counters, the boxes and the tiles' view: everything a push and the sync kernels touch.
//  Inner_t: the tiles' span particles
template<typename Inner_t>
class TileSetSpan
{
    template<typename>
    friend struct CrossTileCopyDAO;
    template<typename>
    friend struct TileSetBlockDAO;
    template<typename>
    friend class TileSetVector;

public:
    using inner_vector_t = Particles<Inner_t::options.with_storage(StorageMode::VECTOR)>;
    using Tile_vt        = ParticlesTileSpan<Inner_t>;
    using Tile_t         = ParticlesTileVector<inner_vector_t>;
    using Tiles_t        = damn::core::TileSetView<Tile_vt, damn::core::ViewSpan<Tile_vt, Tile_t>,
                                                   damn::core::ViewSpan<Tile_vt*, Tile_t*>>;
    using SIZE_T         = damn::core::default_span_size_t;

    auto static constexpr dimension    = Inner_t::dimension;
    auto static constexpr dim          = dimension;
    auto static constexpr alloc_mode   = Inner_t::alloc_mode;
    auto static constexpr storage_mode = StorageMode::SPAN;
    // tiles with a cell map (AoSCMTS): host only, moves registered and applied on the vector
    auto static constexpr mapped = is_mapped(Inner_t::layout_mode);
    // tiles of per cell arrays (AoSPCTS): the counters are the arrays' own, per cell
    auto static constexpr per_cell = is_per_cell(Inner_t::layout_mode);
    using Particle_t               = typename ParticleDefaults<dim>::Particle_t;
    using box_t                    = damn::core::Box<int, dim>;
    using lobox_t                  = damn::core::Box<std::uint32_t, dim>;
    using locell_t                 = std::array<std::uint32_t, dim>;

    TileSetSpan(TileSetSpan const&)            = default;
    TileSetSpan(TileSetSpan&&)                 = default;
    TileSetSpan& operator=(TileSetSpan const&) = default;
    TileSetSpan& operator=(TileSetSpan&&)      = default;

    MKN_KUL_FN_SIG_RET auto size() const DAMN_ALL { return size_; }
    auto& box() const DAMN_ALL { return box_; }
    auto& ghost_box() const DAMN_ALL { return ghost_box_; }
    auto ghost_cells() const DAMN_ALL { return ghost_cells_; }

    auto local_cell(std::array<int, dim> const& icell) const DAMN_ALL
    {
        return as_local_cell(ghost_box_, icell);
    }
    auto local_cell(damn::core::Point<int, dim> const& icell) const DAMN_ALL
    {
        return local_cell(icell.toArray());
    }
    auto local_box() const DAMN_ALL
    {
        return damn::core::box_from_zero_to_upper_minus_one(
            ghost_box_.shape().template toArray<std::uint32_t>());
    }
    auto local_box(box_t const& from) const DAMN_ALL
    {
        return lobox_t{local_cell(from.lower), local_cell(from.upper)};
    }

    auto& operator()() DAMN_ALL { return tiles_; }
    auto& operator()() const DAMN_ALL { return tiles_; }
    auto& operator()(locell_t const& cell) DAMN_ALL { return (*tiles_.at(cell))(); }
    auto& operator()(locell_t const& cell) const DAMN_ALL { return (*tiles_.at(cell))(); }

    auto data() DAMN_ALL { return tiles_.data(); }
    auto data() const DAMN_ALL { return tiles_.data(); }

    // the index of the tile owning a ghost box cell (TileSet::tag_cells_)
    MKN_KUL_FN_SIG_RET std::uint32_t tile_of(std::array<int, dim> const& cell) const DAMN_ALL
    {
        DAMN_ASSERT(tiles_.at(local_cell(cell)));
        return tiles_.at(local_cell(cell))->idx();
    }

    // registers a particle moving to another tile. Domain particles are only checked while in
    //  the patch box, level ghosts anywhere: they live in their cell's clamp-owner tile,
    //  including another tile's ghost cells. Level ghosts leaving the ghost box stay where they
    //  are, post_move_sync deletes them
    template<auto particle_type>
    auto& move_check(auto const& pt, std::size_t const idx, auto& particle) DAMN_ALL
        requires(!per_cell);

    // per cell tiles: every change of cell registers, a leaver at its old cell, an arrival at
    //  the new cell of its destination tile (dst_tile)
    template<auto particle_type>
    auto& move_check(auto const& pt, std::size_t const idx, auto& particle) DAMN_ALL
        requires(per_cell);

    // where a particle of tile src now in cell goes: Domain leaving the patch box stays in its
    //  tile's ghost layer, a level ghost leaving the ghost box nowhere (none())
    template<auto type>
    MKN_KUL_FN_SIG_RET std::uint32_t dst_tile(std::array<int, dim> const& cell,
                                              std::uint32_t const src) const DAMN_ALL;
    MKN_KUL_FN_SIG_RET auto none() const DAMN_ALL
    {
        return static_cast<std::uint32_t>(tiles_.size());
    }

    // copies the registered leavers into their new tiles, then removes them: CPU tile by tile,
    //  GPU_UNIFIED a launch per pass on the stream in args, else the default stream
    template<auto type, typename... Args>
    void sync(Args&&... args) DAMN_ALL;

protected:
    TileSetSpan() = default;

    void static sort(auto from, auto to) DAMN_ALL { damn::core::seq_sort(from, to); }

    Tiles_t tiles_{{}, nullptr, 0, nullptr, {}};

    // per tile: leavers (indexes into the tile), their count, arrivals expected, leavers handled
    damn::core::Span<damn::core::Span<std::size_t>> gaps_;
    damn::core::Span<SIZE_T> gap_idx_, add_into_, left_;

    std::size_t size_        = 0;
    std::size_t ghost_cells_ = 0;
    box_t box_, ghost_box_;
};


template<typename Inner_t>
class TileSetVector : public TileSetSpan<typename Inner_t::view_t>
{
    using This = TileSetVector<Inner_t>;
    using Base = TileSetSpan<typename Inner_t::view_t>;

    template<typename>
    friend struct CrossTileCopyDAO;

public:
    using Tile_t   = Base::Tile_t;
    using SIZE_T   = Base::SIZE_T;
    using box_t    = Base::box_t;
    using locell_t = Base::locell_t;
    using Base::dim;
    using Base::local_cell;
    using Particle_t = Base::Particle_t;
    using value_type = Particle_t;

    auto static constexpr alloc_mode   = Inner_t::alloc_mode;
    auto static constexpr layout_mode  = Inner_t::layout_mode;
    auto static constexpr storage_mode = StorageMode::VECTOR;

    template<typename T>
    using vector_t = damn::Vector<T, particle_allocation(alloc_mode)>;

    TileSetVector(box_t const& box, auto const ghost_cells);
    TileSetVector(TileSetVector const& that);
    TileSetVector(TileSetVector&& that) noexcept;
    TileSetVector& operator=(TileSetVector const& that);
    TileSetVector& operator=(TileSetVector&& that) noexcept;

    auto& operator()() { return tiles_; }
    auto& operator()() const { return tiles_; }
    auto& operator()(locell_t const& cell) { return (*tiles_.at(cell))(); }
    auto& operator()(locell_t const& cell) const { return (*tiles_.at(cell))(); }

    void emplace_back(Particle_t const& p);
    template<typename... Args>
    void emplace_back(double const weight, Args&&... args)
    {
        emplace_back(Particle_t{weight, args...});
    }
    void push_back(Particle_t const& p) { emplace_back(p); }

    using Base::mapped;
    using Base::per_cell;

    // flat tiles: the span's. Mapped tiles: the tile's cell map follows the particle, a leaver
    //  is unmapped until on_moved
    template<auto particle_type>
    auto& move_check(auto const& pt, std::size_t const idx, auto& particle)
    {
        move_check_<particle_type>(pt, idx, particle);
        return *this;
    }

    // the tiles' spans and the counters' views on the current storage, each tile's gaps grown to
    //  its size: before a push, whatever appended to the tiles (refinement does not call
    //  on_appended)
    void reset_views();

    // recount, gap sizing, views: after a raw append, or the end of on_moved()
    template<auto type = ParticleType::Domain>
    void on_appended();

    // applies move_check's registered moves: grows the tiles by their arrivals, the sync, then
    //  on_appended()
    template<auto type>
    void on_moved(auto&&... args)
        requires(!mapped);

    // host: each leaver emplaced into the tile owning its new cell (mapped there), then the
    //  leavers swap-popped, the moved last particle remapped
    template<auto type>
    void on_moved()
        requires(mapped);

    // removes every particle matching pred, handing each to on_erase first. Descending swap-pop
    //  per tile, the cell map kept without a remap
    void erase_if(auto&& pred, auto&& on_erase)
        requires(mapped);
    void erase_if(auto&& pred)
        requires(mapped)
    {
        erase_if(pred, [](auto const&) {});
    }

    // removes the given mapped particles of tile ti (any order, no duplicates) by descending
    //  swap-pop. No on_appended(): callers erase over several tiles, then call it once
    void erase_in_tile(std::size_t const ti, std::vector<std::size_t>& idxs)
        requires(mapped);

    MKN_KUL_FN_SIG_RET bool is_consistent() const
        requires(mapped);

    // every particle in the cell of its own cell, the total the sum of the tiles'
    MKN_KUL_FN_SIG_RET bool is_consistent() const
        requires(per_cell);

    void clear();

    // GPU_UNIFIED, one block per listed tile: removes the particles pred(particle) selects.
    //  pred runs on the device
    template<typename Pred>
    void erase_if_on_device(std::vector<std::size_t> const& tiles, Pred const pred);

    // GPU_UNIFIED, one block per listed tile: moves the particles pred(particle) selects into
    //  dst, each into the dst tile owning its cell. pred runs on the device
    template<typename Pred>
    void move_if_on_device(This& dst, std::vector<std::size_t> const& tiles, Pred const pred);

    // GPU_UNIFIED: appends n particles from device accessible memory, each into the tile owning
    //  its cell, thread per particle. Every cell must be in the ghost box, as for emplace_back
    template<auto type = ParticleType::Domain>
    void append_on_device(Particle_t const* const particles, std::size_t const n);

    template<auto type>
    void trim()
    {
    }

protected:
    using Base::add_into_;
    using Base::gap_idx_;
    using Base::left_;
    using Base::size_;

    // tiles grown by their arrivals, their spans at the pre-move sizes: the copies append there
    void reserve_arrivals()
        requires(!per_cell);
    void reserve_arrivals()
        requires(per_cell);

    // tile i's gaps grown to its size: before a push, whatever appended
    void grow_gaps_(std::size_t const i)
        requires(!per_cell);
    void grow_gaps_(std::size_t const i)
        requires(per_cell);

    template<auto particle_type>
    void move_check_(auto const& pt, std::size_t const idx, auto& particle)
        requires(!mapped)
    {
        Base::template move_check<particle_type>(pt, idx, particle);
    }
    template<auto particle_type>
    void move_check_(auto const& pt, std::size_t const idx, auto& particle)
        requires(mapped);

    // a tile's own bookkeeping after an append. A cell map follows its emplace_backs: no remap
    template<auto type>
    void static tile_appended_(auto& inner)
        requires(!mapped)
    {
        inner.template on_appended<type>();
    }
    template<auto type>
    void static tile_appended_(auto& /*inner*/)
        requires(mapped)
    {
    }

    // swap-pop of particle idx, a mapped last particle remapped to idx
    void static swap_pop_(auto& ps, std::size_t const idx)
        requires(mapped);

    void zero_counters();

    // tiles build from the patch box, `.at()` maps the ghost box
    damn::core::GhostClampedTileSet<Tile_t, alloc_mode> tiles_;

    vector_t<vector_t<std::size_t>> gaps_v_;
    vector_t<damn::core::Span<std::size_t>> gap_spans_;
    vector_t<SIZE_T> gap_idx_v_, add_into_v_, left_v_;
};


template<typename Super_>
struct TileSetParticles : public Super_
{
    using Super      = Super_;
    using Particle_t = typename Super::Particle_t;

    auto static constexpr alloc_mode   = Super::alloc_mode;
    auto static constexpr dimension    = Super::dimension;
    auto static constexpr storage_mode = Super::storage_mode;
    auto static constexpr size_of_particle() { return sizeof(Particle_t); }

    TileSetParticles(TileSetParticles&&)                 = default;
    TileSetParticles& operator=(TileSetParticles&&)      = default;
    TileSetParticles(TileSetParticles const&)            = default;
    TileSetParticles& operator=(TileSetParticles const&) = default;

    template<typename... Args>
    TileSetParticles(Args&&... args)
        requires std::is_constructible_v<Super, Args&&...>
    DAMN_ALL : Super{std::forward<Args>(args)...}
    {
    }

    // no begin() / end(): tiled, enumerate() / per_particle() instead

    // mapped: its tile's cell map
    auto nbr_particles_in(std::array<int, dimension> const arr) const
        requires(Super::mapped)
    {
        return (*this)()[this->tile_of(arr)]().nbr_particles_in(arr);
    }
    auto nbr_particles_in(damn::core::Box<int, dimension> const box) const
        requires(Super::mapped)
    {
        std::size_t n = 0;
        damn::core::for_each_point(
            box, [&](auto const& cell) { n += nbr_particles_in(cell.toArray()); });
        return n;
    }

    // per cell: its tile's cell
    auto nbr_particles_in(std::array<int, dimension> const arr) const
        requires(Super::per_cell)
    {
        auto const& pc = (*this)()[this->tile_of(arr)]();
        return pc(pc.local_cell(arr)).size();
    }
    auto nbr_particles_in(damn::core::Box<int, dimension> const box) const
        requires(Super::per_cell)
    {
        std::size_t n = 0;
        damn::core::for_each_point(
            box, [&](auto const& cell) { n += nbr_particles_in(cell.toArray()); });
        return n;
    }

    // the mean per cell of the tile owning arr
    auto nbr_particles_in(std::array<int, dimension> const arr) const
        requires(!Super::mapped and !Super::per_cell)
    {
        auto const& tile = (*this)()[this->tile_of(arr)];
        return tile().size() / tile.size();
    }

    // the tiles whose lower corner is in box, whole
    auto nbr_particles_in(damn::core::Box<int, dimension> const box) const
        requires(!Super::mapped and !Super::per_cell)
    {
        std::size_t n = 0;
        for (std::size_t i = 0; i < (*this)().size(); ++i)
            if (auto const& tile = (*this)()[i]; isIn(tile.lower, box))
                n += tile().size();
        return n;
    }

    // through (*this)(): a vector's own tiles, not its base's spans (current at the syncs only)
    MKN_KUL_FN_SIG_RET auto max_size() const
    {
        std::size_t max = 0;
        for (std::size_t i = 0; i < (*this)().size(); ++i)
            if (auto const s = (*this)()[i]().size(); s > max)
                max = s;
        return max;
    }

    void print() const {}
    void check() const
        requires(!Super::per_cell);
    void check() const // the per cell arrays' own counters
        requires(Super::per_cell)
    {
    }
};



template<typename Vector_t>
ParticlesTileVector<Vector_t>::ParticlesTileVector(
    damn::core::Box<std::int32_t, Super::dimension> const& box, std::size_t const ghost_cells)
    : Super{box}
    , storage_{make_particles<Vector_t>(box, ghost_cells)}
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
auto& TileSetSpan<Inner_t>::move_check(auto const& pt, std::size_t const idx,
                                       auto& particle) DAMN_ALL
    requires(!per_cell)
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
auto& TileSetSpan<Inner_t>::move_check(auto const& pt, std::size_t const idx,
                                       auto& particle) DAMN_ALL
    requires(per_cell)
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
    void copy_in() DAMN_ALL
        requires(Span_t::per_cell)
    {
        auto& src = ps.tiles_[tidx]();
        src.copy_out([&](auto const& cell) DAMN_ALL -> std::decay_t<decltype(src)>* {
            auto const dst = ps.template dst_tile<type>(cell, static_cast<std::uint32_t>(tidx));
            return dst != ps.none() ? &ps.tiles_[dst]() : nullptr;
        });
    }
    template<auto type>
    void rm_left() DAMN_ALL
        requires(Span_t::per_cell)
    {
        ps.tiles_[tidx]().remove_registered();
    }

    template<auto type>
    void copy_in() DAMN_ALL
        requires(!Span_t::per_cell)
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
    void rm_left() DAMN_ALL
        requires(!Span_t::per_cell)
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
TileSetVector<Inner_t>::TileSetVector(box_t const& box, auto const ghost_cells)
    : tiles_{box, static_cast<std::size_t>(ghost_cells), static_cast<std::size_t>(ghost_cells)}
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
void TileSetVector<Inner_t>::grow_gaps_(std::size_t const i)
    requires(!per_cell)
{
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
    requires(!mapped)
{
    reserve_arrivals();
    Base::template sync<type>(args...);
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


#endif /* PLAMN_CORE_DATA_PARTICLES_ARRAYS_PARTICLES_TILED_HPP */
