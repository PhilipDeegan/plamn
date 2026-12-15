#ifndef PLAMN_CORE_DATA_PARTICLES_APPENDING_CELL_APPENDING_HPP
#define PLAMN_CORE_DATA_PARTICLES_APPENDING_CELL_APPENDING_HPP

// particles given cell by cell into a host array of any layout: the room for them and for
//  arrivals, a chunked array's cells reserved first (per tile for chunked tiles), then each cell's
//  particles emplaced (doc/core/data/particles/appending.md)

#include "plamn/core/data/particles/appending/particles_appending.hpp"
#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/particles_def.hpp"

#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace plamn::core
{
// what is appended: counts[i] particles in each cell of cells (i: its flat C order index), room
//  for arrivals as ppc particles per cell of cells' border at over_alloc
template<typename Box>
struct CellParticles
{
    Box const& cells;
    std::span<std::uint32_t const> counts;
    std::size_t ppc;
    double over_alloc;
};

// emit(i, out): cell i's counts[i] particles appended to out (out.emplace_back(weight, iCell,
//  delta, v)), out the array or the tile array holding the cell; then on_appended<type>
template<auto type, typename Particles_t, typename Box>
void append_cells(Particles_t& particles, CellParticles<Box> const& in, auto&& emit)
{
    static constexpr auto dim = Particles_t::dimension;
    auto const flat           = [&](auto const& p) {
        return Chunks<dim>::flat(in.cells, damn::core::Point<int, dim>{p});
    };
    // the room: every particle, and arrivals
    if constexpr (is_tiled(Particles_t::layout_mode)
                  and !requires { requires Particles_t::chunked; })
        core::reserve(particles, in.cells, in.ppc, in.over_alloc);
    else
    {
        std::size_t total = 0;
        for (auto const n : in.counts)
            total += n;
        if constexpr (requires { particles.reserve(total); }) // not per cell (AoSPCTS)
            particles.reserve(total + arrival_room(in.cells, in.ppc, in.over_alloc));
    }

    if constexpr (is_tiled(Particles_t::layout_mode)
                  and requires { requires Particles_t::chunked; })
    { // each tile's own cells reserved in its array once, then written in place
        for (auto& tile : particles())
            if (auto const own = in.cells * tile)
            {
                auto& array = tile();
                damn::core::for_each_point(*own, [&](auto const& p) {
                    if (auto const n = in.counts[flat(p)])
                        array.expect_arrivals(p.toArray(), n);
                });
                array.lay_out_arrivals(); // a first fill: no sort on the device
                damn::core::for_each_point(*own, [&](auto const& p) {
                    if (auto const i = flat(p); in.counts[i])
                        emit(i, array);
                });
            }
    }
    else
    {
        if constexpr (Particles_t::layout_mode == LayoutMode::SoAChunked)
        { // each cell's particles reserved first, then written in place
            damn::core::for_each_point(in.cells, [&](auto const& p) {
                if (auto const n = in.counts[flat(p)])
                    particles.expect_arrivals(p.toArray(), n);
            });
            particles.lay_out_arrivals();
        }
        damn::core::for_each_point(in.cells, [&](auto const& p) {
            if (auto const i = flat(p); in.counts[i])
                emit(i, particles);
        });
    }
    particles.template on_appended<type>();
}

} // namespace plamn::core

#endif // PLAMN_CORE_DATA_PARTICLES_APPENDING_CELL_APPENDING_HPP
