#ifndef PLAMN_AMR_DEVICE_SPLIT_HPP
#define PLAMN_AMR_DEVICE_SPLIT_HPP

// a refine's particle split on the device (ParticleSplitter): a piece's coarse particles, packed
//  by damn (DeviceItemBlock), split a thread per parent, their children in the fine box written
//  straight into a chunked array's chunks (append_generated_on_device), staged for a tile set
//  (device_items_appended, placed by items_appended): doc/amr/device_items.md

#include "damn/core/def/damn_config.hpp"

#if DAMN_HAVE_GPU

#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particle_spec.hpp"
#include "plamn/core/def.hpp"

#include "plamn/amr/device_items.hpp"
#include "plamn/amr/refine.hpp"
#include "plamn/amr/resources.hpp"

#include "damn/amr/inter_level.hpp" // damn::amr::DeviceItemBlock (device_refine.hpp)
#include "damn/core/exec/kernels.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/scratch.hpp"

#include "mkn/gpu/scan.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace plamn::amr::detail
{
template<typename Splitter, typename Particles, std::uint32_t gw>
    requires(splits_on_device<Particles>)
void split_on_device(ParticleResource<Particles, gw>& dst,
                     damn::core::Box<int, Particles::dimension> const& box,
                     damn::amr::DeviceItemBlock<Particles::dimension> const& block);

// fn(child) per child in box of the block's item j (a parent, its cell shifted already, its
//  columns stored as spec)
template<typename Splitter, core::ParticleSpec spec, std::size_t dim>
void for_each_child(damn::amr::DeviceItemBlock<dim> const& block,
                    damn::core::Box<int, dim> const& box, std::size_t j, auto&& fn) DAMN_ALL;



template<typename Splitter, typename Particles, std::uint32_t gw>
    requires(splits_on_device<Particles>)
void split_on_device(ParticleResource<Particles, gw>& dst,
                     damn::core::Box<int, Particles::dimension> const& box,
                     damn::amr::DeviceItemBlock<Particles::dimension> const& block)
{
    // the kernels' scratch: device memory, counted (damn::AllocatedBytes), not constructed
    static constexpr damn::AllocationSpec scratch_spec{damn::Allocators::device, false};
    auto constexpr dim  = Particles::dimension;
    auto constexpr spec = Particles::options.particle;
    static_assert(damn::amr::DeviceItemDestination<ParticleResource<Particles, gw>, dim>,
                  "core::splits_on_device: a layout split on the device has device item hooks");
    if (block.layout != columns_layout<dim, spec>())
        throw std::runtime_error("plamn::amr::split_on_device: not particle columns");
    auto const items = block.items;
    if (items == 0)
        return;

    // per parent its children in box, their scan: the thread's scratch
    damn::core::Scratch<std::uint32_t, scratch_spec> counts{items}, scan{items};
    auto* const counts_ = counts.data();
    auto* const scan_   = scan.data();
    damn::kernel::launch(items, [=] DAMN_ALL() {
        auto const j     = damn::kernel::idx();
        std::uint32_t in = 0;
        for_each_child<Splitter, spec>(block, box, j, [&](auto const&) { ++in; });
        counts_[j] = in;
    });
    auto const n = mkn::gpu::exclusive_scan(counts_, scan_, items);
    if (n == 0)
        return;

    if constexpr (detail::is_device_chunked<Particles>)
    { // straight into their chunks: none staged
        auto const shell = dst.particles->shell();
        damn::core::Scratch<core::chunk_offset_t, scratch_spec> ranks{n};
        core::chunked::append_generated_on_device(
            *dst.particles, items, n,
            [=] DAMN_ALL(std::size_t const j, auto&& fn) {
                for_each_child<Splitter, spec>(block, box, j, [&](auto const& child) {
                    fn(core::Chunks<dim>::flat(shell, child.iCell()),
                       [&](auto const& to, std::size_t const slot) {
                           to.weight[slot] = child.weight();
                           to.store_motion(slot, child);
                       });
                });
            },
            scan_, ranks.data());
    }
    else
    { // staged for the tile set (device_items_appended), placed by items_appended
        auto const out = device_items_appended(dst, n);
        damn::kernel::launch(items, [=] DAMN_ALL() {
            auto const j = damn::kernel::idx();
            auto at      = scan_[j];
            for_each_child<Splitter, spec>(block, box, j, [&](auto const& child) {
                auto const put = [&](std::size_t const c, auto const v) { // v as stored
                    __builtin_memcpy(out.columns[c] + at * sizeof(v), &v, sizeof(v));
                };
                put(0, child.weight());
                for (std::size_t d = 0; d < dim; ++d)
                {
                    core::component_t<spec.delta> delta{};
                    core::store_delta(delta, child.delta()[d]);
                    put(1 + d, delta);
                }
                for (std::size_t k = 0; k < 3; ++k)
                    put(1 + dim + k, core::component_t<spec.v>(child.v()[k]));
                for (std::size_t d = 0; d < dim; ++d)
                    out.cell[d][at] = child.iCell()[d];
                ++at;
            });
        });
    }
    DAMN_WITH_MKN_GPU(mkn::gpu::sync()); // the scratch read: done before it goes
}

template<typename Splitter, core::ParticleSpec spec, std::size_t dim>
void for_each_child(damn::amr::DeviceItemBlock<dim> const& block,
                    damn::core::Box<int, dim> const& box, std::size_t const j, auto&& fn) DAMN_ALL
{
    core::Particle<dim> parent; // decoded once
    auto const cell = block.cell(j);
    parent.weight() = block.template value<double>(0, j);
    for (std::size_t d = 0; d < dim; ++d)
    {
        parent.iCell()[d] = cell[d];
        parent.delta()[d] = block.template value<core::component_t<spec.delta>>(1 + d, j);
    }
    for (std::size_t k = 0; k < 3; ++k)
        parent.v()[k] = block.template value<core::component_t<spec.v>>(1 + dim + k, j);

    struct Buffer // AoS, for the split patterns
    {
        std::array<core::Particle<dim>, Splitter::nbRefinedPart> particles{};
        auto begin() DAMN_ALL { return particles.begin(); }
        auto size() const DAMN_ALL { return particles.size(); }
    } children;
    constexpr Splitter split{};
    split(to_fine_grid(parent), parent, children);
    for (auto const& child : children.particles)
        if (damn::core::isIn(damn::core::Point<int, dim>{child.iCell()}, box))
            fn(child);
}

} // namespace plamn::amr::detail

namespace plamn::amr
{
template<typename Splitter>
template<typename Particles, std::uint32_t gw>
    requires(detail::splits_on_device<Particles>)
void ParticleSplitter<Splitter>::operator()(
    ParticleResource<Particles, gw>& dst, damn::core::Box<int, Particles::dimension> const&,
    damn::core::Box<int, Particles::dimension> const& box,
    damn::amr::DeviceItemBlock<Particles::dimension> const& block) const
{
    detail::split_on_device<Splitter>(dst, box, block);
}
} // namespace plamn::amr

#endif // DAMN_HAVE_GPU

#endif /* PLAMN_AMR_DEVICE_SPLIT_HPP */
