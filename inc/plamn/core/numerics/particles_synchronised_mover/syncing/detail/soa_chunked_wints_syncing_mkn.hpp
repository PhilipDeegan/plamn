#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_SOA_CHUNKED_WINTS_SYNCING_MKN_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_SOA_CHUNKED_WINTS_SYNCING_MKN_HPP

// SoAChunkedWinTS in unified memory: a level's sync on the device, from the push's keys, each
//  particle that changed cell straight into the tile array owning its new cell (no halo: nothing
//  to settle). Each step a launch over every tile array of the level:
//  doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md

#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/mutators/chunked/on_device.hpp"
#include "plamn/core/data/particles/mutators/tiled.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/syncing/detail/soa_chunked_syncing_mkn.hpp"

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (launchers, Vec_t: GPU builds)
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/operators.hpp"
#include "damn/core/operators.hpp"

#include "mkn/gpu.hpp"
#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core::detail
{

// a tile set's view (tile_of on the device)
template<typename View>
TileSetSpan<View> tile_set_span_(TileSetSpan<View> const& s)
{
    return s;
}

// the sync of a level's SoAChunkedWinTS particles on the device: per patch and population its
//  three tile sets added (the domain's, the level ghosts', the patch ghosts'), then run. Kept by
//  its caller between syncs (clear): the tables in unified memory, no allocation once grown
template<typename TileSet_t>
class LevelSyncOnDevice
{
    using Array_t             = std::remove_cvref_t<decltype(std::declval<TileSet_t&>()()[0]())>;
    using Span_t              = decltype(tile_set_span_(std::declval<TileSet_t const&>()));
    using offsets_t           = std::remove_cvref_t<decltype(std::declval<Array_t&>().old_starts_)>;
    using staged_t            = std::remove_cvref_t<decltype(std::declval<Array_t&>().staged_)>;
    static constexpr auto dim = Array_t::dimension;
    template<typename T>
    using vec_t                            = damn::core::gpu::Vec_t<T>;
    std::uint32_t constexpr static nowhere = std::numeric_limits<std::uint32_t>::max();

public:
    // a tile array as the kernels read it (device copyable): its index ranges in the level's
    //  slots (sources), cells and dirty words (sources)
    struct Array
    {
        chunked::DeviceColumns<dim> cols;
        chunk_offset_t* starts;
        chunk_offset_t* sizes;
        chunk_offset_t* arrivals;
        chunk_offset_t* head_room;
        chunk_offset_t* tail_room;
        chunk_offset_t const* regions;
        chunk_offset_t const* keys;  // a source's, per slot: the push's
        chunk_offset_t const* dirty; // a source's, per word of 32 chunks
        damn::core::Box<int, dim> shell;
        std::uint32_t set, kind; // its population's in sets, its Destination there
        std::size_t cells, slots, first_slot, first_cell, first_word;
        bool laid_out; // sorted with its regions: room for arrivals in its gaps
    };
    // a patch's population: its cells' fates, its tile sets (by Destination) and their first
    //  arrays
    struct Set
    {
        DeviceSyncCells<dim, BoxSpan<dim>> cells; // its boxes in boxes_ (from first_box)
        std::uint32_t first_box;
        std::array<Span_t, 3> tiles;
        std::array<std::uint32_t, 3> first;
    };

    void clear();
    void add(TileSet_t& domain, TileSet_t& level_ghost, TileSet_t& patch_ghost, auto const& boxing);
    void operator()();

private:
    struct Dest
    {
        std::uint32_t array;
        chunk_offset_t key;
    };
    // where slot i of a goes (array nowhere: dropped), as PostMoveSyncCells' fates: owned to the
    //  domain tile owning the cell, a level ghost kept to the level ghost tile owning it, else
    //  to the patch ghosts' when they take it
    static Dest dest_(Array const* arrays, Set const* sets, Array const& a,
                      std::size_t const i) DAMN_ALL
    {
        auto const key = a.keys[i];
        if (key == chunked::left_shell) // a level ghost out of every box keeping it
            return {nowhere, 0};
        auto const cell = Chunks<dim>::cell(a.shell, key);
        damn::core::Point<int, dim> const p{cell};
        auto const& s = sets[a.set];
        std::uint32_t kind;
        if (s.cells.owned(p))
            kind = to_domain;
        else if (a.kind == to_level_ghost and s.cells.keep_level_ghost(p))
            kind = to_level_ghost;
        else if (s.cells.to_patch_ghost(p))
            kind = to_patch_ghost;
        else
            return {nowhere, 0};
        auto const d   = s.first[kind] + s.tiles[kind].tile_of(cell);
        auto const& to = arrays[d];
        DAMN_ASSERT(isIn(p, to.shell)); // a tile's array holds the ghost cells it owns
        return {d, static_cast<chunk_offset_t>(Chunks<dim>::flat(to.shell, cell))};
    }
    // the chunk holding slot i of a (sorted): the last whose start is at or before i (a later
    //  one starting at i would be empty, after i's chunk)
    static std::size_t chunk_of_(Array const& a, std::size_t const i) DAMN_ALL
    {
        std::size_t lo = 0, hi = a.cells;
        while (hi - lo > 1)
            if (auto const mid = (lo + hi) / 2; a.starts[mid] <= i)
                lo = mid;
            else
                hi = mid;
        return lo;
    }
    // the last array whose range (field) starts at or before g
    template<auto field>
    static std::size_t find_(Array const* arrays, std::size_t const n, std::size_t const g) DAMN_ALL
    {
        std::size_t lo = 0, hi = n;
        while (hi - lo > 1)
            if (auto const mid = (lo + hi) / 2; arrays[mid].*field <= g)
                lo = mid;
            else
                hi = mid;
        return lo;
    }
    Array entry_(Array_t& arr, bool const source, std::uint32_t const set,
                 std::uint32_t const kind);
    void refresh_(std::size_t const ai); // its pointers again: after a lay out
    // the flagged arrays without particles (before their arrivals) laid out on the device, no
    //  particle moved: each chunk's region its arrivals and a quarter more (and one), the rest of
    //  its slots the last's. Columns grown on the host when short (every slot a gap); a kernel
    //  for all
    void relay_(std::vector<std::size_t> const& empty);
    void split_(); // each chunk's arrivals' room, the arrays short flagged

    vec_t<Array> arrays_;
    vec_t<Set> sets_;
    vec_t<damn::core::Box<int, dim>> boxes_; // the sets' non level ghost boxes
    std::vector<Array_t*> host_;
    std::vector<std::array<TileSet_t*, 3>> host_sets_;
    std::size_t slots_ = 0, cells_ = 0, words_ = 0;

    offsets_t counts_; // movers, cursor, per array: left, arrived, short of room
    offsets_t movers_; // per mover: its array, key, rank in the key's chunk
    staged_t staged_;  // the movers, out of their slots until placed
    std::vector<chunk_offset_t> taken_;
    vec_t<std::size_t> relays_, caps_; // relay_'s arrays and their slots
};


template<typename TileSet_t>
void LevelSyncOnDevice<TileSet_t>::clear()
{
    arrays_.clear();
    sets_.clear();
    boxes_.clear();
    host_.clear();
    host_sets_.clear();
    slots_ = cells_ = words_ = 0;
}

template<typename TileSet_t>
auto LevelSyncOnDevice<TileSet_t>::entry_(Array_t& arr, bool const source, std::uint32_t const set,
                                          std::uint32_t const kind) -> Array
{
    auto const shell     = arr.shell();
    std::size_t const nc = shell.size();
    if (arr.layout_.spans() != nc) // never laid out: no chunks yet
        arr.layout_.resize(nc);
    Array a{};
    a.shell      = shell;
    a.set        = set;
    a.kind       = kind;
    a.cells      = nc;
    a.slots      = source ? arr.slots() : 0;
    a.keys       = source ? arr.slots_.data() : nullptr;
    a.dirty      = source ? arr.dirty_.data() : nullptr;
    a.first_slot = slots_;
    a.first_cell = cells_;
    a.first_word = words_;
    slots_ += a.slots;
    cells_ += nc;
    words_ += source ? (nc + 31) / 32 : 0;
    return a;
}

template<typename TileSet_t>
void LevelSyncOnDevice<TileSet_t>::refresh_(std::size_t const ai)
{
    auto& arr        = *host_[ai];
    auto& a          = arrays_[ai];
    a.cols           = chunked::DeviceColumns<dim>::of(arr);
    auto const state = arr.layout_.state();
    a.starts         = state.view.starts;
    a.sizes          = state.view.sizes;
    a.arrivals       = state.arrivals;
    a.head_room      = state.view.head;
    a.tail_room      = state.view.tail;
    a.regions        = state.regions;
    a.laid_out       = arr.sorted() and *state.regions_laid;
}

template<typename TileSet_t>
void LevelSyncOnDevice<TileSet_t>::add(TileSet_t& domain, TileSet_t& level_ghost,
                                       TileSet_t& patch_ghost, auto const& boxing)
{
    auto const set = static_cast<std::uint32_t>(sets_.size());
    std::array<TileSet_t*, 3> const tile_sets{&domain, &level_ghost, &patch_ghost};
    std::array<std::uint32_t, 3> first{};
    for (std::uint32_t kind = 0; kind < 3; ++kind)
    {
        first[kind] = static_cast<std::uint32_t>(arrays_.size());
        for (auto& tile : (*tile_sets[kind])())
        {
            auto& arr = tile();
            // the push's record: its keys (patch ghosts are not pushed)
            bool const source = kind != to_patch_ghost and arr.crossers_valid_;
            arrays_.push_back(entry_(arr, source, set, kind));
            host_.push_back(&arr);
            refresh_(arrays_.size() - 1);
        }
    }
    auto const first_box = static_cast<std::uint32_t>(boxes_.size());
    for (auto const& box : boxing.nonLevelGhostBox)
        boxes_.push_back(box);
    sets_.push_back(
        Set{DeviceSyncCells<dim, BoxSpan<dim>>{
                boxing, {nullptr, static_cast<std::uint32_t>(boxing.nonLevelGhostBox.size())}},
            first_box,
            {tile_set_span_(domain), tile_set_span_(level_ghost), tile_set_span_(patch_ghost)},
            first});
    host_sets_.push_back(tile_sets);
}

template<typename TileSet_t>
void LevelSyncOnDevice<TileSet_t>::relay_(std::vector<std::size_t> const& empty)
{
#if DAMN_HAVE_MKN_GPU
    if (empty.empty())
        return;
    using Launcher = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
    // the arrays' arrivals (counted on the device, after the sync before this) bound their
    //  regions: per cell at most its arrivals, a quarter more and one
    std::vector<std::size_t> grown;
    for (auto const ai : empty)
    {
        auto& arr               = *host_[ai];
        std::size_t const cells = arrays_[ai].cells;
        std::size_t const in    = arr.total_size_; // its arrivals, already added
        std::size_t const need  = in + in / 4 + cells;
        if (arr.slots() < need)
        {
            std::apply([&](auto&... c) { (c.resize(need + need / 2, /*copy=*/false), ...); },
                       arr.as_tuple());
            grown.push_back(ai);
        }
        auto const state    = arr.layout_.state();
        *state.capacity     = arr.slots();
        *state.regions_laid = true;
        arr.sorted_         = true;
        arr.sorted_size_    = arr.slots();
        refresh_(ai);
    }
    for (auto const ai : grown) // every slot a gap
    {
        auto* const w           = arrays_[ai].cols.weight;
        std::size_t const slots = host_[ai]->slots();
        Launcher{slots}([=] DAMN_ALL() {
            if (auto const i = damn::kernel::idx(); i < slots)
                w[i] = 0;
        });
    }
    relays_.resize(empty.size(), /*copy=*/false);
    std::copy(empty.begin(), empty.end(), relays_.begin());
    auto* const A        = arrays_.data();
    auto const* const R  = relays_.data();
    std::size_t const nr = empty.size();
    caps_.resize(nr, /*copy=*/false);
    for (std::size_t r = 0; r < nr; ++r)
        caps_[r] = host_[empty[r]]->slots();
    auto const* const caps = caps_.data();
    Launcher{nr}([=] DAMN_ALL() { // an array a thread: its cells in order
        auto const r = damn::kernel::idx();
        if (r >= nr)
            return;
        auto const& a   = A[R[r]];
        auto* const reg = const_cast<chunk_offset_t*>(a.regions);
        std::size_t pos = 0;
        for (std::size_t c = 0; c < a.cells; ++c)
        {
            std::size_t const in = a.arrivals[c];
            reg[c]               = static_cast<chunk_offset_t>(pos);
            a.starts[c]          = static_cast<chunk_offset_t>(pos);
            a.sizes[c] = a.head_room[c] = a.tail_room[c] = 0;
            pos += in + in / 4 + (in > 0);
        }
        reg[a.cells] = static_cast<chunk_offset_t>(caps[r]);
    });
#else
    (void)empty;
#endif
}

template<typename TileSet_t>
void LevelSyncOnDevice<TileSet_t>::split_()
{
#if DAMN_HAVE_MKN_GPU
    {
        using Op            = damn::core::Operators<chunk_offset_t, /*atomic=*/true, /*GPU=*/true>;
        using Launcher      = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, false>;
        std::size_t const n = arrays_.size();
        std::size_t const cells = cells_;
        auto* const A           = arrays_.data();
        auto* const short_of    = counts_.data() + 2 + 2 * n;
        Launcher{cells}([=] DAMN_ALL() {
            auto const g = damn::kernel::idx();
            if (g >= cells)
                return;
            auto const ai = find_<&Array::first_cell>(A, n, g);
            auto const& a = A[ai];
            auto const c  = g - a.first_cell;
            // a lay out's room for them reserved already: split again with the rest
            std::size_t const arriving
                = std::size_t{a.arrivals[c]} + a.head_room[c] + a.tail_room[c];
            a.head_room[c] = a.tail_room[c] = 0;
            if (arriving == 0)
                return;
            std::size_t const head = a.starts[c] - a.regions[c];
            std::size_t const tail = a.regions[c + 1] - (a.starts[c] + a.sizes[c]);
            if (arriving > head + tail)
            {
                Op{short_of[ai]}.max_return_old(1); // many cells may flag it
                return;
            }
            auto const [h, t] = split_arrivals(arriving, head, tail);
            a.head_room[c]    = static_cast<chunk_offset_t>(h);
            a.tail_room[c]    = static_cast<chunk_offset_t>(t);
        });
    }
#endif
}

template<typename TileSet_t>
void LevelSyncOnDevice<TileSet_t>::operator()()
{
    DAMN_LOG_SCOPE(2, "SoAChunkedWinTS::LevelSyncOnDevice");
    if (slots_ == 0) // no slot pushed: the pushed arrays' (empty) records dropped
    {
        for (std::size_t ai = 0; ai < arrays_.size(); ++ai)
            if (arrays_[ai].keys)
            {
                host_[ai]->crossers_valid_ = false;
                host_[ai]->size_valid_     = true;
            }
        return;
    }
    // the counters and the movers' indices are chunk_offset_t: a level's movers, at most its
    //  pushed slots, counted in it
    if (slots_ > std::numeric_limits<chunk_offset_t>::max())
        throw std::runtime_error("LevelSyncOnDevice: more pushed slots than chunk_offset_t holds");
    for (auto& set : sets_) // boxes_ grown by every add: its pointers now
        set.cells.non_level_ghost.data = boxes_.data() + set.first_box;
#if DAMN_HAVE_MKN_GPU
    {
        using Op       = damn::core::Operators<chunk_offset_t, /*atomic=*/true, /*GPU=*/true>;
        using Launcher = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
        static constexpr auto alloc = Array_t::alloc_mode;
        std::size_t const n         = arrays_.size();
        std::size_t const slots     = slots_;
        std::size_t const cells     = cells_;
        auto* const A               = arrays_.data();
        auto const* const S         = sets_.data();

        // 1. per chunk zeroed: arrivals (the movers' ranks, below), head_room (its leavers here)
        //  and tail_room (its arrivals here: room is split after compaction)
        counts_.resize(2 + 3 * n, /*copy=*/false);
        auto* const counts = counts_.data();
        damn::core::mem::fill<alloc>(counts, 2 + 3 * n, chunk_offset_t{0});
        Launcher{cells}([=] DAMN_ALL() {
            if (auto const g = damn::kernel::idx(); g < cells)
            {
                auto const& a = A[find_<&Array::first_cell>(A, n, g)];
                auto const c  = g - a.first_cell;
                a.arrivals[c] = a.head_room[c] = a.tail_room[c] = 0;
            }
        });
        // the movers counted: per source and its chunks, per destination and its chunks
        auto const moved = [=] DAMN_ALL(Array const& a, std::size_t const i) {
            return a.keys[i] != chunked::stayed and a.cols.weight[i] != 0;
        };
        Launcher{slots}([=] DAMN_ALL() {
            auto const g = damn::kernel::idx();
            if (g >= slots)
                return;
            auto const ai = find_<&Array::first_slot>(A, n, g);
            auto const& a = A[ai];
            auto const i  = g - a.first_slot;
            if (!moved(a, i))
                return;
            Op{counts[2 + ai]}.increment_return_old();
            Op{a.head_room[chunk_of_(a, i)]}.increment_return_old();
            if (auto const d = dest_(A, S, a, i); d.array != nowhere)
            {
                Op{counts[0]}.increment_return_old();
                Op{counts[2 + n + d.array]}.increment_return_old();
                Op{A[d.array].tail_room[d.key]}.increment_return_old();
            }
        });
        // the arrays a chunk's arrivals would not fit (its region less what it keeps), or
        //  without the device layout, flagged: laid out after the compaction
        Launcher{cells}([=] DAMN_ALL() {
            auto const g = damn::kernel::idx();
            if (g >= cells)
                return;
            auto const ai = find_<&Array::first_cell>(A, n, g);
            auto const& a = A[ai];
            auto const c  = g - a.first_cell;
            if (a.tail_room[c] == 0)
                return;
            if (!a.laid_out
                or a.tail_room[c]
                       > (a.regions[c + 1] - a.regions[c]) - (a.sizes[c] - a.head_room[c]))
                Op{counts[2 + 2 * n + ai]}.max_return_old(1); // many cells may flag it
        });
        // the level's one read: the staging's size, the totals, the arrays to lay out
        taken_.resize(2 + 3 * n);
        mkn::gpu::take(counts, taken_.data(), taken_.size());
        std::size_t const m = taken_[0];
        std::size_t left    = 0;
        for (std::size_t ai = 0; ai < n; ++ai)
            left += taken_[2 + ai];
        std::vector<std::size_t> lay_out, relay; // sorted on the host, laid out on the device
        for (std::size_t ai = 0; ai < n; ++ai)
            if (taken_[2 + 2 * n + ai])
                (!arrays_[ai].keys and host_[ai]->total_size_ == 0 ? relay : lay_out).push_back(ai);
        for (std::size_t ai = 0; ai < n; ++ai)
        { // the kernels below run in order after this: the counts are the arrays' already
            auto& arr = *host_[ai];
            arr.total_size_ += taken_[2 + n + ai];
            if (arrays_[ai].keys)
            {
                arr.total_size_ -= taken_[2 + ai];
                arr.crossers_valid_ = false;
                arr.size_valid_     = true;
            }
        }

        // 2. the movers staged with their destination and rank there, every leaver's slot a hole
        if (left > 0)
        {
            std::apply([&](auto&... col) { (col.resize(m, /*copy=*/false), ...); },
                       staged_.as_tuple());
            movers_.resize(3 * m, /*copy=*/false);
            auto const st  = chunked::DeviceColumns<dim>::of(staged_);
            auto* const mv = movers_.data();
            Launcher{slots}([=] DAMN_ALL() {
                auto const g = damn::kernel::idx();
                if (g >= slots)
                    return;
                auto const& a = A[find_<&Array::first_slot>(A, n, g)];
                auto const i  = g - a.first_slot;
                if (!moved(a, i))
                    return;
                if (auto const d = dest_(A, S, a, i); d.array != nowhere)
                {
                    auto const k  = Op{counts[1]}.increment_return_old();
                    mv[k]         = d.array;
                    mv[m + k]     = d.key;
                    mv[2 * m + k] = Op{A[d.array].arrivals[d.key]}.increment_return_old();
                    st.assign(k, a.cols, i);
                }
                a.cols.weight[i] = 0; // a hole
            });

            // 3. the sources' chunks that lost particles (the push's dirty bits) compacted
            std::size_t const words = words_;
            auto const is_dirty     = [=] DAMN_ALL(Array const& a, std::size_t const c) {
                return ((a.dirty[c / 32] >> (c % 32)) & 1u) != 0;
            };
#if DAMN_HAVE_MKN_GPU_HW
            using Blocks = damn::core::gpu::BlockPerLauncher</*sync=*/false>;
            // a block per dirty word (32 chunks), 8 warps a block, each 4 of its chunks
            std::uint32_t constexpr static threads = 256, warps = threads / 32;
            Blocks{words, threads}([=] DAMN_ALL() {
                auto const b  = static_cast<std::size_t>(Blocks::block_idx());
                auto const& a = A[find_<&Array::first_word>(A, n, b)];
                auto const t  = Blocks::thread_idx();
                for (std::uint32_t k = t / 32; k < 32; k += warps)
                {
                    auto const c = (b - a.first_word) * 32 + k;
                    if (c < a.cells and is_dirty(a, c)) // warp uniform
                        compact_chunk_(a.cols, a.starts, a.sizes, c, t % 32);
                }
            });
#else // mkn.gpu's CPU backend: a chunk at a time
            Launcher{words * 32}([=] DAMN_ALL() {
                auto const g = damn::kernel::idx();
                if (g >= words * 32)
                    return;
                auto const& a = A[find_<&Array::first_word>(A, n, g / 32)];
                auto const c  = g - a.first_word * 32;
                if (c < a.cells and is_dirty(a, c))
                    compact_chunk_serial_(a.cols, a.starts, a.sizes, c);
            });
#endif
        }

        if (m > 0)
        {
            // 4. room for the arrivals within each chunk's region; the flagged arrays laid out
            //  first (sorted on the device, the arrivals in its gaps), after the kernels before:
            //  as the flat sync when short of room, a wait and a read more
            Launcher{cells}([=] DAMN_ALL() { // the counts of 1. done with: no room reserved
                if (auto const g = damn::kernel::idx(); g < cells)
                {
                    auto const& a  = A[find_<&Array::first_cell>(A, n, g)];
                    auto const c   = g - a.first_cell;
                    a.head_room[c] = a.tail_room[c] = 0;
                }
            });
            if (!lay_out.empty() or !relay.empty())
            {
                mkn::gpu::sync();
                damn::core::mem::fill<alloc>(counts + 2 + 2 * n, n, chunk_offset_t{0});
                relay_(relay);
                for (auto const ai : lay_out)
                {
                    host_[ai]->sort();
                    refresh_(ai);
                }
            }
            split_();
            if (!lay_out.empty() or !relay.empty())
            {
                mkn::gpu::take(counts + 2 + 2 * n, taken_.data(), n);
                for (std::size_t ai = 0; ai < n; ++ai)
                    if (taken_[ai])
                        throw std::runtime_error(
                            "LevelSyncOnDevice: short of room after a lay out");
            }

            // 5. each mover into its slot, then the chunks with their arrivals
            auto const st        = chunked::DeviceColumns<dim>::of(staged_);
            auto const* const mv = movers_.data();
            Launcher{m}([=] DAMN_ALL() {
                auto const k = damn::kernel::idx();
                if (k >= m)
                    return;
                auto const& a = A[mv[k]];
                auto const c  = mv[m + k];
                auto const r  = mv[2 * m + k];
                auto const h  = a.head_room[c];
                a.cols.assign(r < h ? a.starts[c] - h + r : a.starts[c] + a.sizes[c] + (r - h), st,
                              k);
            });
            Launcher{cells}([=] DAMN_ALL() {
                auto const g = damn::kernel::idx();
                if (g >= cells)
                    return;
                auto const& a = A[find_<&Array::first_cell>(A, n, g)];
                auto const c  = g - a.first_cell;
                a.starts[c] -= a.head_room[c];
                a.sizes[c] += a.head_room[c] + a.tail_room[c];
                a.head_room[c] = a.tail_room[c] = a.arrivals[c] = 0;
            });
        }
    }
#endif

    for (auto const& [domain, level_ghost, patch_ghost] : host_sets_)
    { // the tile sets' counts and views (their tiles stay sorted: no lay out)
        domain->template on_appended<ParticleType::Domain>();
        level_ghost->template on_appended<ParticleType::LevelGhost>();
        patch_ghost->template on_appended<ParticleType::PatchGhost>();
    }
}

} // namespace plamn::core::detail

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_SOA_CHUNKED_WINTS_SYNCING_MKN_HPP
