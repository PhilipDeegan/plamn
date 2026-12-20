#ifndef PLAMN_CORE_DATA_PARTICLES_MUTATORS_TILED_DEVICE_ITEMS_HPP
#define PLAMN_CORE_DATA_PARTICLES_MUTATORS_TILED_DEVICE_ITEMS_HPP

// chunked tiles in unified memory as one array over their set's ghost box, for damn's device
//  items (amr/device_items.hpp): doc/amr/device_items.md

#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/mutators/chunked/on_device.hpp"
#include "plamn/core/data/particles/particles_def.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (launchers: GPU builds)
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/scratch.hpp"
#include "damn/core/operators.hpp"
#include "damn/core/vector.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/span/floating.hpp"

#if DAMN_HAVE_MKN_GPU
#include "mkn/gpu.hpp"
#include "mkn/gpu/span/floating.hpp"
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept> // IWYU pragma: keep (non GPU builds throw)
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core
{
template<typename Inner_t>
class TileSetSpan;

// per ghost box cell (C order) its runs: one per tile array holding the cell (a domain leaver
//  stays in its tile's halo, so a ghost cell may be in several). Built once (a set's tiles never
//  change), their offsets and sizes refilled per copy. Arrivals are staged for the set, then put
//  in their tiles' chunks by place_incoming_in_tiles
template<typename Array_t>
struct TileSetDeviceItems
{
    static constexpr auto dim = Array_t::dimension;
    template<typename T>
    using vec_t = damn::Vector<T, particle_allocation(Array_t::alloc_mode)>;

    vec_t<std::uint32_t> runs;                   // per cell its first run, then their end
    vec_t<std::size_t> groups;                   // per run its tile
    vec_t<chunk_offset_t> local;                 // per run its cell in its tile's shell
    vec_t<chunk_offset_t> offsets, sizes;        // per run, per copy
    vec_t<chunk_offset_t const*> starts, counts; // per tile (null: no particles)
    vec_t<std::byte const*> bases;               // per column, per tile
    // starts, counts and bases as last written: rewritten only when a tile's arrays moved, the
    //  device's copies otherwise never touched by the host
    std::vector<chunk_offset_t const*> starts_were, counts_were;
    std::vector<std::byte const*> bases_were;

    std::remove_cvref_t<decltype(std::declval<Array_t&>().staged_)> staged; // the arrivals
    std::array<vec_t<int>, dim> cells;                                      // their cells
    std::size_t incoming = 0;
};

struct NoTileSetDeviceItems
{
};

template<typename Array_t, bool on_device>
struct tile_set_device_items
{
    using type = NoTileSetDeviceItems;
};
template<typename Array_t>
struct tile_set_device_items<Array_t, true>
{
    using type = TileSetDeviceItems<Array_t>;
};

namespace detail
{
    // a tile set's view, as kernels take it (tile_of)
    template<typename View>
    TileSetSpan<View> tile_set_view(TileSetSpan<View> const& s)
    {
        return s;
    }
} // namespace detail

// the runs of a tile set's ghost box cells (its cache, device_items_): on the host, once
template<typename TileSet_t>
void build_tile_runs(TileSet_t const& set);

// a cluster's staged arrivals (device_items_appended, per set) into the chunks of the tiles owning
//  their cells, every set's at once: each ranked in its tile's chunk, the receiving tiles' room
//  reserved together (mkn::gpu::RegionsReserves; one unsorted or short is laid out), then written
//  and adopted. A fixed number of launches and two read backs per cluster, whatever its tiles
template<typename TileSet_t>
void place_incoming_in_tiles(std::span<TileSet_t* const> sets);
// one set: a cluster of one
template<typename TileSet_t>
void place_incoming_in_tiles(TileSet_t& set);



template<typename TileSet_t>
void build_tile_runs(TileSet_t const& set)
{
    static constexpr auto dim = TileSet_t::dim;
    auto& di                  = set.device_items_;
    auto& tiles               = set();
    auto const cells          = set.ghost_box();
    damn::Vector<std::uint32_t> runs(cells.size() + 1, 0); // on the host: copied over once
    auto const each_run = [&](auto&& fn) {
        for (std::size_t t = 0; t < tiles.size(); ++t)
        {
            auto const shell = tiles[t]().shell();
            if (auto const both = shell * cells)
                damn::core::for_each_point(*both, [&](auto const& c) {
                    fn(t, Chunks<dim>::flat(cells, c), Chunks<dim>::flat(shell, c));
                });
        }
    };
    each_run([&](auto, auto const c, auto) { ++runs[c + 1]; });
    for (std::size_t c = 0; c < cells.size(); ++c)
        runs[c + 1] += runs[c];
    damn::Vector<std::size_t> groups(runs.back());
    damn::Vector<chunk_offset_t> local(runs.back());
    std::vector<std::uint32_t> next(runs.begin(), runs.end());
    each_run([&](auto const t, auto const c, auto const l) {
        auto const r = next[c]++;
        groups[r]    = t;
        local[r]     = static_cast<chunk_offset_t>(l);
    });
    di.runs.copy_values_from(runs);
    di.groups.copy_values_from(groups);
    di.local.copy_values_from(local);
}

namespace detail
{
    // a cluster's receiving set: its view (tile_of), its staged arrivals and their cells, its
    //  first arrival and first tile of the cluster's
    template<typename View, std::size_t dim, ParticleSpec spec>
    struct ClusterSet
    {
        View view;
        chunked::DeviceColumns<dim, spec> from;
        std::array<int const*, dim> cells;
        std::size_t first, first_tile;
    };
    // a cluster's tile: its chunks' layout (arrivals ranked in, room reserved, adopted) and columns
    template<std::size_t dim, ParticleSpec spec>
    struct ClusterTile
    {
        damn::core::Box<int, dim> shell;
        mkn::kul::FloatingSpanView<chunk_offset_t> layout;
        chunk_offset_t* arrivals;
        chunked::DeviceColumns<dim, spec> to;
        std::size_t first_cell; // among the receiving tiles' cells (adopt)
    };
    // the last of n starting at or before g (firsts ascending)
    MKN_KUL_FN_SIG_ALL_RET std::size_t last_at(auto const* const items, std::size_t const n,
                                               std::size_t const g, auto const& first)
    {
        std::size_t lo = 0, hi = n;
        while (hi - lo > 1)
            if (auto const mid = (lo + hi) / 2; first(items[mid]) <= g)
                lo = mid;
            else
                hi = mid;
        return lo;
    }
    void cluster_tile_into(auto& t, auto& arr) // t: a ClusterTile, arr: a tile's array
    {
        t.shell    = arr.shell();
        t.layout   = arr.layout_.view();
        t.arrivals = arr.layout_.state().arrivals;
        t.to       = chunked::device_columns(arr);
    }
} // namespace detail

template<typename TileSet_t>
void place_incoming_in_tiles(std::span<TileSet_t* const> sets)
{
#if DAMN_HAVE_MKN_GPU
    static constexpr auto dim = TileSet_t::dim;
    using Launcher            = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
    using Op   = damn::core::Operators<chunk_offset_t, /*atomic=*/true, /*GPU=*/true>;
    using View = decltype(detail::tile_set_view(*sets[0]));
    auto static constexpr spec = TileSet_t::inner_vector_t::options.particle;
    using Set                  = detail::ClusterSet<View, dim, spec>;
    using Tile                 = detail::ClusterTile<dim, spec>;
    struct Tables // kept between receives: no allocation once grown
    {
        damn::core::gpu::Vec_t<Set> sets;
        damn::core::gpu::Vec_t<Tile> tiles;
        std::vector<TileSet_t*> receiving;
        std::vector<std::size_t> first_tile; // per receiving set (host)
        std::vector<chunk_offset_t> counts;
        damn::core::gpu::Vec_t<std::size_t> receivers; // the tiles with arrivals (adopt reads)
        std::vector<std::size_t> reserved; // per receiver its index in reserves, or none
        mkn::gpu::RegionsReserves<chunk_offset_t> reserves;
    };
    static thread_local Tables c;
    c.sets.clear();
    c.tiles.clear();
    c.receiving.clear();
    c.first_tile.clear();

    std::size_t n = 0;
    for (auto* const set : sets)
    {
        auto& di = set->device_items_;
        if (di.incoming == 0)
            continue;
        std::array<int const*, dim> cells;
        for (std::size_t d = 0; d < dim; ++d)
            cells[d] = di.cells[d].data();
        c.sets.push_back(Set{detail::tile_set_view(*set), chunked::device_columns(di.staged), cells,
                             n, c.tiles.size()});
        n += di.incoming;
        di.incoming = 0;
        c.receiving.push_back(set);
        c.first_tile.push_back(c.tiles.size());
        for (auto& tile : (*set)())
        {
            auto& arr = tile();
            if (arr.layout_.spans() != arr.shell().size()) // never laid out: no chunks yet
                arr.layout_.resize(arr.shell().size());
            detail::cluster_tile_into(c.tiles.emplace_back(), arr);
        }
    }
    if (n == 0)
        return;
    std::size_t const ns = c.sets.size(), nt = c.tiles.size();

    // per arrival its tile, its key and its rank in its chunk; per tile its arrivals
    damn::core::Scratch<chunk_offset_t, damn::AllocationSpec{damn::Allocators::device, false}>
        scratch{3 * n + nt};
    auto* const tile_of = scratch.data();
    auto* const key_of  = tile_of + n;
    auto* const rank_of = key_of + n;
    auto* const counts  = rank_of + n;
    auto const* const S = c.sets.data();
    auto* const T       = c.tiles.data();
    Launcher{nt}([=] DAMN_ALL() {
        if (auto const t = damn::kernel::idx(); t < nt)
            counts[t] = 0;
    });
    Launcher{n}([=] DAMN_ALL() {
        auto const k = damn::kernel::idx();
        if (k >= n)
            return;
        auto const& s = S[detail::last_at(S, ns, k, [](auto const& e) { return e.first; })];
        std::array<int, dim> cell;
        for (std::size_t d = 0; d < dim; ++d)
            cell[d] = s.cells[d][k - s.first];
        auto const g   = static_cast<chunk_offset_t>(s.first_tile + s.view.tile_of(cell));
        auto const key = static_cast<chunk_offset_t>(Chunks<dim>::flat(T[g].shell, cell));
        tile_of[k]     = g;
        key_of[k]      = key;
        rank_of[k]     = Op{T[g].arrivals[key]}.increment_return_old();
        Op{counts[g]} += 1;
    });
    c.counts.resize(nt);
    mkn::gpu::take(counts, c.counts.data(), nt); // waits for the kernels before

    // the receiving tiles' room: together, an unsorted one laid out with its arrivals
    auto const tile_at = [&](std::size_t const g) -> auto& {
        auto const s = detail::last_at(c.first_tile.data(), ns, g, [](auto const f) { return f; });
        return (*c.receiving[s])()[g - c.first_tile[s]]();
    };
    std::size_t constexpr none = static_cast<std::size_t>(-1);
    c.receivers.clear();
    c.reserved.clear();
    c.reserves.clear();
    for (std::size_t g = 0; g < nt; ++g)
        if (c.counts[g])
        {
            auto& arr                     = tile_at(g);
            *arr.layout_.state().expected = true;
            c.receivers.push_back(g);
            if (arr.sorted())
                c.reserved.push_back(c.reserves.add(arr.layout_.state()));
            else
            { // the chunks no longer bound it: laid out with its arrivals (a sort)
                c.reserved.push_back(none);
                arr.reserve_arrivals();
            }
        }
    c.reserves();
    std::size_t cells = 0;
    for (std::size_t r = 0; r < c.receivers.size(); ++r)
    {
        auto const g = c.receivers[r];
        auto& arr    = tile_at(g);
        if (c.reserved[r] != none and !c.reserves.fits(c.reserved[r]))
            arr.sort(); // short: laid out again, the arrivals in each chunk's room
        detail::cluster_tile_into(T[g], arr); // the layout and columns as they are now
        T[g].first_cell = cells;
        cells += T[g].shell.size();
    }

    // written into their room, then adopted by their chunks
    Launcher{n}([=] DAMN_ALL() {
        auto const k = damn::kernel::idx();
        if (k >= n)
            return;
        auto const& s = S[detail::last_at(S, ns, k, [](auto const& e) { return e.first; })];
        auto const& t = T[tile_of[k]];
        auto const c_ = key_of[k];
        t.to.assign(chunked::arrival_slot(t.layout.starts[c_], t.layout.sizes[c_],
                                          t.layout.head[c_], rank_of[k]),
                    s.from, k - s.first);
    });
    auto const* const Rd = c.receivers.data();
    std::size_t const nr = c.receivers.size();
    Launcher{cells}([=] DAMN_ALL() {
        auto const i = damn::kernel::idx();
        if (i >= cells)
            return;
        auto const& t
            = T[Rd[detail::last_at(Rd, nr, i, [&](auto const g) { return T[g].first_cell; })]];
        auto const cc = i - t.first_cell;
        auto const v  = t.layout;
        v.starts[cc] -= v.head[cc];
        v.sizes[cc] += v.head[cc] + v.tail[cc];
        v.head[cc] = v.tail[cc] = 0;
    });
    for (auto const g : c.receivers)
        tile_at(g).total_size_ += c.counts[g];
    mkn::gpu::sync();
    for (auto* const set : c.receiving)
        set->on_appended();
#else
    (void)sets;
    throw std::runtime_error("place_incoming_in_tiles needs mkn.gpu");
#endif
}

template<typename TileSet_t>
void place_incoming_in_tiles(TileSet_t& set)
{
    TileSet_t* const one[] = {&set};
    place_incoming_in_tiles(std::span<TileSet_t* const>{one});
}

} // namespace plamn::core

#endif /* PLAMN_CORE_DATA_PARTICLES_MUTATORS_TILED_DEVICE_ITEMS_HPP */
