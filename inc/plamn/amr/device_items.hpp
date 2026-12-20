#ifndef PLAMN_AMR_DEVICE_ITEMS_HPP
#define PLAMN_AMR_DEVICE_ITEMS_HPP

// damn's device item hooks for unified memory SoAChunked particles (their columns, the cells
//  their chunks) and SoAChunkedWinTS tile sets (each ghost cell's runs in the tile arrays holding
//  it): doc/amr/device_items.md

#include "damn/core/def/damn_config.hpp"

#if DAMN_HAVE_GPU

#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/mutators/chunked/on_device.hpp"
#include "plamn/core/data/particles/mutators/tiled/device_items.hpp"
#include "plamn/core/data/particles/particle_components.hpp"
#include "plamn/core/def.hpp"

#include "plamn/amr/resources.hpp"

#include "damn/amr/copy.hpp" // damn::amr::DeviceItems (device_items.hpp, after copy.hpp)
#include "damn/core/exec/kernels.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

namespace plamn::amr
{
namespace detail
{
    template<typename P>
    bool constexpr is_device_chunked = P::layout_mode == core::LayoutMode::SoAChunked
                                       and P::alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
    template<typename P>
    bool constexpr is_device_wints = P::layout_mode == core::LayoutMode::SoAChunkedWinTS
                                     and P::alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
    // the layouts' matrix (core::splits_on_device), a GPU allocator its precondition
    template<typename P>
    bool constexpr splits_on_device = P::alloc_mode == damn::AllocatorMode::GPU_UNIFIED
                                      and core::splits_on_device(P::layout_mode);

    // weight, delta.., v..: an item's columns, iCell left out (its chunk's cell), each as spec
    //  stores it (particle_spec.hpp)
    template<std::size_t dim, core::ParticleSpec spec>
    damn::amr::ItemColumns constexpr columns_layout()
    {
        damn::amr::ItemColumns layout;
        layout.bytes[layout.n++] = sizeof(double);
        for (std::size_t d = 0; d < dim; ++d)
            layout.bytes[layout.n++] = sizeof(core::component_t<spec.delta>);
        for (std::size_t d = 0; d < 3; ++d)
            layout.bytes[layout.n++] = sizeof(core::component_t<spec.v>);
        return layout;
    }

    // addresses only: nothing read on the host
    template<std::size_t dim>
    void columns_of(auto const& c, auto& columns)
    {
        using byte_t = std::remove_pointer_t<std::remove_cvref_t<decltype(columns[0])>>;
        columns[0]   = reinterpret_cast<byte_t*>(&c.weight[0]);
        for (std::size_t k = 0; k < dim; ++k)
            columns[1 + k] = reinterpret_cast<byte_t*>(&c.delta[k][0]);
        for (std::size_t k = 0; k < 3; ++k)
            columns[1 + dim + k] = reinterpret_cast<byte_t*>(&c.v[k][0]);
    }

    // n arriving items into staged columns and their cells (no iCell column), from item was
    template<std::size_t dim>
    damn::amr::DeviceItemsOut<dim> staged_out(auto& staged, auto& cells, std::size_t const was,
                                              std::size_t const now)
    {
        std::apply([&](auto&... col) { (col.resize(now), ...); }, staged.as_tuple());
        for (auto& c : cells)
            c.resize(now);
        damn::amr::DeviceItemsOut<dim> out{
            {}, columns_layout<dim, std::decay_t<decltype(staged)>::spec>(), {}};
        columns_of<dim>(core::chunked::device_columns(staged), out.columns);
        for (std::size_t k = 0; k < out.layout.n; ++k)
            out.columns[k] += was * out.layout.bytes[k];
        for (std::size_t d = 0; d < dim; ++d)
            out.cell[d] = cells[d].data() + was;
        return out;
    }
} // namespace detail

template<typename Particles, std::uint32_t gw>
    requires(detail::is_device_chunked<std::remove_const_t<Particles>>)
damn::amr::DeviceItems<Particles::dimension> device_items(ParticleResource<Particles, gw> const& r)
{
    auto constexpr dim = Particles::dimension;
    auto const& p      = *r.particles;
    if (!p.sorted()) // its chunks give a cell's particles only once sorted
        throw std::runtime_error("plamn::amr::device_items: particles not sorted");
    std::array<std::byte const*, damn::amr::max_item_columns> columns{};
    detail::columns_of<dim>(
        core::chunked::device_columns(const_cast<std::remove_const_t<Particles>&>(p)),
        columns); // addresses only
    return damn::amr::one_block_items<dim>(
        p.shell(), p.starts_data(), p.sizes_data(), columns,
        detail::columns_layout<dim, Particles::options.particle>());
}

// a tile set's ghost box cells, each a run per tile array holding it (a domain leaver stays in its
//  tile's halo): the runs' offsets and sizes from the tiles' chunks, on the device
template<typename Particles, std::uint32_t gw>
    requires(detail::is_device_wints<std::remove_const_t<Particles>>)
damn::amr::DeviceItems<Particles::dimension> device_items(ParticleResource<Particles, gw> const& r)
{
    auto constexpr dim    = Particles::dimension;
    auto constexpr layout = detail::columns_layout<dim, Particles::options.particle>();
    auto const& p         = *r.particles;
    auto& di              = p.device_items_; // mutable: a cache
    auto const& tiles     = p();
    std::size_t const nt  = tiles.size();
    auto const cells      = p.ghost_box();
    if (di.runs.size() != cells.size() + 1)
        core::build_tile_runs(p);
    static thread_local std::vector<core::chunk_offset_t const*> starts, counts; // now
    static thread_local std::vector<std::byte const*> bases;
    starts.resize(nt);
    counts.resize(nt);
    bases.resize(layout.n * nt);
    for (std::size_t t = 0; t < nt; ++t) // addresses only, on the host
    {
        auto const& arr = tiles[t]();
        bool const some = arr.size() > 0;
        if (some and !arr.sorted()) // its chunks give a cell's particles only once sorted
            throw std::runtime_error("plamn::amr::device_items: tile particles not sorted");
        starts[t] = some ? arr.starts_data() : nullptr;
        counts[t] = some ? arr.sizes_data() : nullptr;
        std::array<std::byte const*, damn::amr::max_item_columns> columns{};
        detail::columns_of<dim>(
            core::chunked::device_columns(const_cast<std::remove_cvref_t<decltype(arr)>&>(arr)),
            columns);
        for (std::size_t k = 0; k < layout.n; ++k)
            bases[k * nt + t] = columns[k];
    }
    // the device's copies written only if they differ from what was (a host copy: the device's
    //  never read here)
    auto const written = [](auto& device, auto& were, auto const& now) {
        if (were == now)
            return;
        were = now;
        device.resize(now.size(), /*copy=*/false);
        std::copy(now.begin(), now.end(), device.begin());
    };
    written(di.starts, di.starts_were, starts);
    written(di.counts, di.counts_were, counts);
    written(di.bases, di.bases_were, bases);
    std::size_t const nr = di.groups.size();
    di.offsets.resize(nr, /*copy=*/false);
    di.sizes.resize(nr, /*copy=*/false);
    if (nr > 0) // on the stream before the copy's kernels: not waited for
    {
        using Launcher           = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
        auto const* const groups = di.groups.data();
        auto const* const local  = di.local.data();
        auto const* const st     = di.starts.data();
        auto const* const ct     = di.counts.data();
        auto* const offsets      = di.offsets.data();
        auto* const sizes        = di.sizes.data();
        Launcher{nr}([=] DAMN_ALL() {
            auto const i = damn::kernel::idx();
            if (i >= nr)
                return;
            auto const t = groups[i];
            offsets[i]   = st[t] ? st[t][local[i]] : 0;
            sizes[i]     = st[t] ? ct[t][local[i]] : 0;
        });
    }
    damn::amr::DeviceItems<dim> items{cells, {}, layout, di.runs.data()};
    for (std::size_t k = 0; k < layout.n; ++k)
        items.columns[k] = {.bases   = di.bases.data() + k * nt,
                            .groups  = di.groups.data(),
                            .offsets = di.offsets.data(),
                            .sizes   = di.sizes.data(),
                            .leaves  = nr,
                            .scale   = layout.bytes[k]};
    return items;
}

// the arriving items into the array's staged columns, their cells beside (no iCell column):
//  items_appended places them in their chunks
template<typename Particles, std::uint32_t gw>
    requires(detail::is_device_chunked<Particles>)
damn::amr::DeviceItemsOut<Particles::dimension>
device_items_appended(ParticleResource<Particles, gw>& r, std::size_t const n)
{
    auto& p        = *r.particles;
    auto const was = p.incoming_;
    p.incoming_ += n;
    return detail::staged_out<Particles::dimension>(p.staged_, p.incoming_cells_, was, p.incoming_);
}

// the arriving items staged for the tile set: items_appended puts each in the tile owning its
//  cell
template<typename Particles, std::uint32_t gw>
    requires(detail::is_device_wints<Particles>)
damn::amr::DeviceItemsOut<Particles::dimension>
device_items_appended(ParticleResource<Particles, gw>& r, std::size_t const n)
{
    auto& di       = r.particles->device_items_;
    auto const was = di.incoming;
    di.incoming += n;
    return detail::staged_out<Particles::dimension>(di.staged, di.cells, was, di.incoming);
}

} // namespace plamn::amr

#endif // DAMN_HAVE_GPU

#endif /* PLAMN_AMR_DEVICE_ITEMS_HPP */
