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
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/operators.hpp"
#include "damn/core/vector.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept> // IWYU pragma: keep (non GPU builds throw)
#include <tuple>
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
//  in their tiles' own staging by place_incoming_in_tiles
template<typename Array_t>
struct TileSetDeviceItems
{
    static constexpr auto dim = Array_t::dimension;
    template<typename T>
    using vec_t = damn::Vector<T, particle_allocation(Array_t::alloc_mode)>;

    // a tile's arrivals as place_incoming_in_tiles writes them: its staging from at
    struct Into
    {
        chunked::DeviceColumns<dim> columns;
        std::array<int*, dim> cells;
        std::uint32_t at;
    };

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
    vec_t<std::uint32_t> placed; // per tile its arrivals, then per arrival its tile, its rank
    vec_t<Into> into;            // per tile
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

// a set's staged arrivals (device_items_appended) into the staging of the tiles owning their
//  cells, each tile's then placed in its chunks: a thread per arrival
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

template<typename TileSet_t>
void place_incoming_in_tiles(TileSet_t& set)
{
    auto& di            = set.device_items_;
    std::size_t const n = di.incoming;
    di.incoming         = 0;
    if (n == 0)
        return;
#if DAMN_HAVE_MKN_GPU
    static constexpr auto dim = TileSet_t::dim;
    using Op                  = damn::core::Operators<std::uint32_t, /*atomic=*/true, /*GPU=*/true>;
    auto& tiles               = set();
    std::size_t const nt      = tiles.size();
    di.placed.resize(nt + 2 * n, /*copy=*/false);
    auto* const placed = di.placed.data();
    for (std::size_t t = 0; t < nt; ++t) // the arrivals' entries written on the device
        placed[t] = 0;
    std::array<int const*, dim> cells;
    for (std::size_t d = 0; d < dim; ++d)
        cells[d] = di.cells[d].data();
    { // each arrival's tile, and its rank there
        auto const view = detail::tile_set_view(set);
        damn::kernel::launch(n, [=] DAMN_ALL() {
            auto const k = damn::kernel::idx();
            std::array<int, dim> cell;
            for (std::size_t d = 0; d < dim; ++d)
                cell[d] = cells[d][k];
            auto const t       = view.tile_of(cell);
            placed[nt + k]     = t;
            placed[nt + n + k] = Op{placed[t]}.increment_return_old();
        });
    }
    using Into = typename std::remove_cvref_t<decltype(di)>::Into;
    di.into.resize(nt, /*copy=*/false);
    for (std::size_t t = 0; t < nt; ++t) // the tiles' staging grown by their arrivals
        if (auto const m = placed[t])
        {
            auto& arr      = tiles[t]();
            auto const was = arr.incoming_;
            arr.incoming_ += m;
            std::apply([&](auto&... col) { (col.resize(arr.incoming_), ...); },
                       arr.staged_.as_tuple());
            Into into{
                chunked::DeviceColumns<dim>::of(arr.staged_), {}, static_cast<std::uint32_t>(was)};
            for (std::size_t d = 0; d < dim; ++d)
            {
                arr.incoming_cells_[d].resize(arr.incoming_);
                into.cells[d] = arr.incoming_cells_[d].data();
            }
            di.into[t] = into;
        }
    {
        auto const from  = chunked::DeviceColumns<dim>::of(di.staged);
        auto const* into = di.into.data();
        damn::kernel::launch(n, [=] DAMN_ALL() {
            auto const k    = damn::kernel::idx();
            auto const& to  = into[placed[nt + k]];
            auto const slot = to.at + placed[nt + n + k];
            to.columns.assign(slot, from, k);
            for (std::size_t d = 0; d < dim; ++d)
                to.cells[d][slot] = cells[d][k];
        });
    }
    for (std::size_t t = 0; t < nt; ++t)
        if (placed[t])
            chunked::place_incoming_on_device(tiles[t]());
    set.on_appended();
#else
    throw std::runtime_error("place_incoming_in_tiles needs mkn.gpu");
#endif
}

} // namespace plamn::core

#endif /* PLAMN_CORE_DATA_PARTICLES_MUTATORS_TILED_DEVICE_ITEMS_HPP */
