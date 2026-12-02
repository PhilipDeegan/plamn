#ifndef PLAMN_AMR_DEVICE_ITEMS_HPP
#define PLAMN_AMR_DEVICE_ITEMS_HPP

// damn's device item hooks for unified memory SoAChunked particles: their columns, the cells
//  their chunks: doc/amr/device_items.md

#include "damn/core/def/damn_config.hpp"

#if DAMN_HAVE_GPU && DAMN_HAVE_THRUST

#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/mutators/chunked/on_device.hpp"
#include "plamn/core/data/particles/particle_components.hpp"
#include "plamn/core/def.hpp"

#include "plamn/amr/resources.hpp"

#include "damn/amr/copy.hpp" // damn::amr::DeviceItems (device_items.hpp, after copy.hpp)

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace plamn::amr
{
namespace detail
{
    template<typename P>
    bool constexpr is_device_chunked = P::layout_mode == core::LayoutMode::SoAChunked
                                       and P::alloc_mode == damn::AllocatorMode::GPU_UNIFIED;

    // weight, delta.., v..: an item's columns, iCell left out (its chunk's cell)
    template<std::size_t dim>
    damn::amr::ItemColumns constexpr columns_layout()
    {
        damn::amr::ItemColumns layout;
        for (std::size_t c = 0; c < 1 + dim + 3; ++c)
            layout.bytes[layout.n++] = sizeof(double);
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
} // namespace detail

template<typename Particles, std::uint32_t gw>
    requires(detail::is_device_chunked<std::remove_const_t<Particles>>)
damn::amr::DeviceItems<Particles::dimension> device_items(ParticleResource<Particles, gw> const& r)
{
    auto constexpr dim = Particles::dimension;
    auto const& p      = *r.particles;
    if (!p.sorted()) // its chunks give a cell's particles only once sorted
        throw std::runtime_error("plamn::amr::device_items: particles not sorted");
    damn::amr::DeviceItems<dim> items{
        p.shell(), p.starts_data(), p.sizes_data(), {}, detail::columns_layout<dim>()};
    detail::columns_of<dim>(
        core::chunked::DeviceColumns<dim>::of(const_cast<std::remove_const_t<Particles>&>(p)),
        items.columns); // addresses only
    return items;
}

// the arriving items into the array's staged columns, their cells beside (no iCell column):
//  items_appended places them in their chunks
template<typename Particles, std::uint32_t gw>
    requires(detail::is_device_chunked<Particles>)
damn::amr::DeviceItemsOut<Particles::dimension>
device_items_appended(ParticleResource<Particles, gw>& r, std::size_t const n)
{
    auto constexpr dim = Particles::dimension;
    auto& p            = *r.particles;
    auto const was     = p.incoming_;
    p.incoming_ += n;
    std::apply([&](auto&... col) { (col.resize(p.incoming_), ...); }, p.staged_.as_tuple());
    for (auto& cells : p.incoming_cells_)
        cells.resize(p.incoming_);
    damn::amr::DeviceItemsOut<dim> out{{}, detail::columns_layout<dim>(), {}};
    detail::columns_of<dim>(core::chunked::DeviceColumns<dim>::of(p.staged_), out.columns);
    for (std::size_t k = 0; k < out.layout.n; ++k)
        out.columns[k] += was * sizeof(double);
    for (std::size_t d = 0; d < dim; ++d)
        out.cell[d] = p.incoming_cells_[d].data() + was;
    return out;
}

} // namespace plamn::amr

#endif // DAMN_HAVE_GPU && DAMN_HAVE_THRUST

#endif /* PLAMN_AMR_DEVICE_ITEMS_HPP */
