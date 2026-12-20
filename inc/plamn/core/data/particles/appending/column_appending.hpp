#ifndef PLAMN_CORE_DATA_PARTICLES_APPENDING_COLUMN_APPENDING_HPP
#define PLAMN_CORE_DATA_PARTICLES_APPENDING_COLUMN_APPENDING_HPP

// particles given as host columns (weight, iCell, delta, v: e.g. numpy arrays) into an array of
//  any layout, all in a box's cells: grouped by cell, then cell by cell (append_cells), or on the
//  device for GPU_UNIFIED SoAChunked (doc/core/data/particles/appending.md)

#include "plamn/core/data/particles/appending/cell_appending.hpp"
#include "plamn/core/data/particles/appending/particles_appending.hpp"
#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/mutators/chunked/on_device.hpp"
#include "plamn/core/data/particles/particles_def.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/operators.hpp"
#include "damn/core/memory/scratch.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace plamn::core
{
// n particles: particle k's weight[k], iCell[k * dim + d], delta[k * dim + d], v[k * 3 + d]
template<std::size_t dim>
struct ParticleColumns
{
    std::span<double const> weight;
    std::span<int const> iCell;
    std::span<double const> delta;
    std::span<double const> v;

    MKN_KUL_FN_SIG_RET std::size_t size() const { return weight.size(); }

    MKN_KUL_FN_SIG_RET std::array<int, dim> cell(std::size_t const k) const
    {
        std::array<int, dim> c;
        for (std::size_t d = 0; d < dim; ++d)
            c[d] = iCell[k * dim + d];
        return c;
    }
};

// the columns into particles, every particle in cells (else throws); room for arrivals as the
//  mean count per cell at over_alloc
template<auto type, typename Particles_t, typename Box>
void append_columns(Particles_t& particles, Box const& cells,
                    ParticleColumns<Particles_t::dimension> const& in, double const over_alloc)
{
    static constexpr auto dim = Particles_t::dimension;
    auto const n              = in.size();
    if (in.iCell.size() != n * dim or in.delta.size() != n * dim or in.v.size() != n * 3)
        throw std::runtime_error("plamn::core::append_columns: columns of different lengths");
    for (std::size_t k = 0; k < n; ++k)
        if (!damn::core::isIn(damn::core::Point<int, dim>{in.cell(k)}, cells))
            throw std::runtime_error("plamn::core::append_columns: particle " + std::to_string(k)
                                     + " is outside the box");

    // the particles by cell: counts, and each cell's in order (a counting sort)
    std::vector<std::uint32_t> counts(cells.size());
    std::vector<std::size_t> order(n), first(cells.size() + 1);
    for (std::size_t k = 0; k < n; ++k)
        ++counts[Chunks<dim>::flat(cells, in.cell(k))];
    for (std::size_t i = 0; i < counts.size(); ++i)
        first[i + 1] = first[i] + counts[i];
    {
        auto next = first;
        for (std::size_t k = 0; k < n; ++k)
            order[next[Chunks<dim>::flat(cells, in.cell(k))]++] = k;
    }
    std::size_t const ppc = cells.size() ? (n + cells.size() - 1) / cells.size() : 0;
    CellParticles<Box> const by_cell{cells, counts, ppc, over_alloc};

    auto const particle = [&](std::size_t const k) {
        std::array<double, dim> delta;
        std::array<double, 3> v;
        for (std::size_t d = 0; d < dim; ++d)
            delta[d] = in.delta[k * dim + d];
        for (std::size_t d = 0; d < 3; ++d)
            v[d] = in.v[k * 3 + d];
        return std::make_tuple(in.weight[k], in.cell(k), delta, v);
    };

    if constexpr (Particles_t::layout_mode == LayoutMode::SoAChunked
                  and Particles_t::alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
    { // the columns copied over in cell order, each particle its own lane
        auto constexpr static alloc_mode = Particles_t::alloc_mode;
        particles.reserve(n + arrival_room(cells, ppc, over_alloc));
        std::vector<double> host((1 + dim + 3) * n); // weight, delta, v: in cell order
        std::vector<chunk_offset_t> keys(n);         // each one's chunk
        auto const shell = particles.shell();
        for (std::size_t j = 0; j < n; ++j)
        {
            auto const k = order[j];
            host[j]      = in.weight[k];
            for (std::size_t d = 0; d < dim; ++d)
                host[(1 + d) * n + j] = in.delta[k * dim + d];
            for (std::size_t d = 0; d < 3; ++d)
                host[(1 + dim + d) * n + j] = in.v[k * 3 + d];
            keys[j] = static_cast<chunk_offset_t>(Chunks<dim>::flat(shell, in.cell(k)));
        }
        damn::core::Scratch<double, alloc_mode> columns{host.size()};
        damn::core::mem::copy<alloc_mode>(columns.data(), host.data(), host.size());
        damn::core::Scratch<chunk_offset_t, alloc_mode> keys_on_device{n};
        damn::core::mem::copy<alloc_mode>(keys_on_device.data(), keys.data(), n);
        damn::core::Scratch<chunk_offset_t, alloc_mode> ranks{n};
        auto const* const h  = columns.data();
        auto const* const ks = keys_on_device.data();
        chunked::append_on_device(
            particles, n, [=] DAMN_ALL(std::size_t const j) { return ks[j]; },
            [=] DAMN_ALL(auto const& to, std::size_t const slot, std::size_t const j) {
                to.weight[slot] = h[j];
                for (std::size_t d = 0; d < dim; ++d)
                    store_delta(to.delta[d][slot], h[(1 + d) * n + j]);
                for (std::size_t d = 0; d < 3; ++d)
                    to.v[d][slot] = h[(1 + dim + d) * n + j];
            },
            ranks.data());
        particles.template on_appended<type>();
    }
    else
        append_cells<type>(particles, by_cell, [&](std::size_t const i, auto& out) {
            for (auto j = first[i]; j < first[i + 1]; ++j)
                std::apply([&](auto const&... p) { out.emplace_back(p...); }, particle(order[j]));
        });
}

} // namespace plamn::core

#endif // PLAMN_CORE_DATA_PARTICLES_APPENDING_COLUMN_APPENDING_HPP
