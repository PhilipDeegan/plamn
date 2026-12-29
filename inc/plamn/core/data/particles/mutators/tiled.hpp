#ifndef PLAMN_CORE_DATA_PARTICLES_MUTATORS_TILED_HPP
#define PLAMN_CORE_DATA_PARTICLES_MUTATORS_TILED_HPP

#include "plamn/core/data/particles/mutators/tiled/device_items.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/def.hpp"

#include "damn/core/data/clusters.hpp"
#include "damn/core/data/tiles/tile_set.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/thrust.hpp" // IWYU pragma: keep
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/math/sort.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/span.hpp"
#include "damn/core/vector.hpp"

#include "mkn/kul/span.hpp"
#include "mkn/kul/std/array.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::core
{
template<typename Type, std::size_t dim>
class Point;
} // namespace damn::core

// tiled particles (AoSTS, SoATS, AoSCMTS, AoSPCTS): doc/core/data/particles/mutators/tiled.md

namespace plamn::core
{

template<auto opts>
class Particles;
// the sync passes per tile (tiled/on_host.hpp), the GPU block per tile operations
//  (tiled/on_device.hpp): declared here, either part compiles on its own
template<typename Span_t>
struct CrossTileCopyDAO; // IWYU pragma: keep
template<typename Span_t>
struct TileSetBlockDAO; // IWYU pragma: keep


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
    // a tile's array: its box and its particle ghost box (its halo); a chunked one without the
    //  untiled arrays' cell map margin (make_particles): its crossers stay within the halo
    auto static make_tile_particles_(damn::core::Box<std::int32_t, Super::dimension> const& box,
                                     std::size_t const ghost_cells)
        requires(is_chunked(Vector_t::layout_mode))
    {
        return Vector_t{damn::core::grow(box, static_cast<int>(ghost_cells))};
    }
    auto static make_tile_particles_(damn::core::Box<std::int32_t, Super::dimension> const& box,
                                     std::size_t const ghost_cells)
        requires(!is_chunked(Vector_t::layout_mode))
    {
        return make_particles<Vector_t>(box, ghost_cells);
    }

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
    // tiles of chunked arrays (SoAChunkedWinTS): cells only in the chunks, moves from the crossers
    auto static constexpr chunked = is_chunked(Inner_t::layout_mode);
    using Particle_t              = typename ParticleDefaults<dim>::Particle_t;
    using box_t                   = damn::core::Box<int, dim>;
    using lobox_t                 = damn::core::Box<std::uint32_t, dim>;
    using locell_t                = std::array<std::uint32_t, dim>;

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
    auto& move_check(auto const& pt, std::size_t const idx, auto& particle)
        requires(!per_cell)
    DAMN_ALL;

    // per cell tiles: every change of cell registers, a leaver at its old cell, an arrival at
    //  the new cell of its destination tile (dst_tile)
    template<auto particle_type>
    auto& move_check(auto const& pt, std::size_t const idx, auto& particle)
        requires(per_cell)
    DAMN_ALL;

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
    template<typename T>
    using span_t = mkn::kul::Span<T, damn::core::default_span_size_t>;

    span_t<span_t<std::size_t>> gaps_;
    span_t<SIZE_T> gap_idx_, add_into_, left_;

    std::size_t size_        = 0;
    std::size_t ghost_cells_ = 0;
    box_t box_, ghost_box_;
};


// whether a tile set's slots hold their cells: chunked tiles' are their chunks' (as the tiles'
//  arrays), the others' always
template<typename Inner_t, bool chunked>
bool constexpr tile_cells_in_slots = true;
template<typename Inner_t>
bool constexpr tile_cells_in_slots<Inner_t, true> = Inner_t::cells_in_slots;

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

    TileSetVector(box_t const& box, auto const ghost_cells, damn::core::TilingSpec const& tiling);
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

    using Base::chunked;
    // chunked tiles: a slot's cell is its chunk's (as the tiles' arrays)
    auto static constexpr cells_in_slots = tile_cells_in_slots<Inner_t, chunked>;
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
        requires(!mapped and !chunked);

    // chunked tiles: each tile's own (its chunks after a resettle or appends), then on_appended()
    template<auto type>
    void on_moved()
        requires(chunked);

    // host: each leaver emplaced into the tile owning its new cell (mapped there), then the
    //  leavers swap-popped, the moved last particle remapped
    template<auto type>
    void on_moved()
        requires(mapped);

    // tiles of chunked arrays (host): the chunked array's interface, each call its tiles', so the
    //  chunked layouts' code takes the tile set as it takes one array
    bool sorted() const
        requires(chunked);
    void sort()
        requires(chunked);
    bool has_slack() const
        requires(chunked);
    void set_slack(double const fraction, box_t const& domain, double const border = 3)
        requires(chunked);
    // level ghosts: each tile's gaps in its part of the ghost layer around domain (set_ghost_slack)
    void set_ghost_slack(double const fraction, box_t const& domain, double const border = 3)
        requires(chunked);
    void compact()
        requires(chunked);
    void begin_crossers()
        requires(chunked);
    // after a push recorded each tile's crossers (add_crosser): those keep(cell) stay, the others
    //  to leave(particle): each tile's resettle_tile, then the halo settle. Returns whether a tile
    //  laid itself out again
    bool resettle(auto const& keep, auto&& leave)
        requires(chunked);
    // tile t's resettle: the crossers keep(cell) within its chunks' cells stay in its chunks (a
    //  crosser into a neighbour tile's cell lands in t's halo: a tile's array covers its cells
    //  and the particle ghost width around them), those kept further out to further(particle),
    //  the others to leave
    bool resettle_tile(std::size_t t, auto const& keep, auto&& leave, auto&& further)
        requires(chunked);
    // the halo settle, after every tile's resettle_tile: each tile takes the chunks of the cells
    //  it owns from its neighbours' halos, whole. Three passes, each finished by every tile before
    //  the next (a tile reads its neighbours' halos): room for them (expect_from_halos), the
    //  copies (take_from_halos), each tile's halo inside the box emptied (clear_halos)
    void expect_from_halos(std::size_t t)
        requires(chunked);
    void take_from_halos(std::size_t t)
        requires(chunked);
    void clear_halos(std::size_t t)
        requires(chunked);
    // a regrid's last transfer from src (an old patch's tile set, read no more): each tile here
    //  still empty takes the old tile sharing the most of its cells in box, its array's storage
    //  and particles (swapped in, reboxed onto this tile's: rebox); the particles of box beyond
    //  each reused array, and the tiles not reused, appended to the tiles owning their cells;
    //  those in a tile's halo settled to their owners. Particles out of box dropped (src's earlier
    //  transfers took them)
    void adopt(TileSetVector& src, box_t const& box)
        requires(chunked);
    // tile t's own cells: its box, not its array's (which reaches over its neighbours' cells,
    //  the halo: the particle ghost width around it)
    MKN_KUL_FN_SIG_RET box_t core_(std::size_t const t) const { return tiles_[t]; }
    // particles whole (their cells known), each into the tile owning its cell
    void append_all(auto const& particles)
        requires(chunked);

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
    // clear, each tile's array emptied keeping its layout where it can (empty_in_place: on the
    //  device a kernel, not waited for; a host reader syncs first)
    void empty_in_place();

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

    // the level's clusters (doc/simulator/clusters.md): a copy receives a cluster's sets together.
    //  Null: a set alone
    damn::core::ClustersSpec const* clusters = nullptr;

    // chunked tiles in unified memory: damn's device items over the set (TileSetDeviceItems).
    //  Not copied: a copy builds its own. Mutable: a cache, filled when a const set is a source
    mutable typename tile_set_device_items<
        std::remove_cvref_t<decltype(std::declval<Tile_t&>()())>,
        chunked and alloc_mode == damn::AllocatorMode::GPU_UNIFIED>::type device_items_;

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
        requires(!mapped and !chunked)
    {
        inner.template on_appended<type>();
    }
    // chunked tiles stay sorted through their own changes (resettle, append_all, the halo
    //  settle): a lay out only for one that is not
    template<auto type>
    void static tile_appended_(auto& inner)
        requires(chunked)
    {
        if (!inner.sorted())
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

    // the gap vectors' owners on the host (the device spec constructs no elements), their spans
    //  in gap_spans_ for the kernels
    std::vector<vector_t<std::size_t>> gaps_v_;
    vector_t<typename Base::template span_t<std::size_t>> gap_spans_;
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


} // namespace plamn::core

#include "plamn/core/data/particles/mutators/tiled/on_device.hpp" // IWYU pragma: export
#include "plamn/core/data/particles/mutators/tiled/on_host.hpp"   // IWYU pragma: export

#endif /* PLAMN_CORE_DATA_PARTICLES_MUTATORS_TILED_HPP */
