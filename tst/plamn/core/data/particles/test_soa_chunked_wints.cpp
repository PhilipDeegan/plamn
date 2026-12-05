// SoAChunkedWinTS: tiles of SoAChunked particles (windows on the patch's untiled fields), the
//  container alone: particles appended reach their cell's tile, each tile sorted into chunks

#include "plamn/core/data/particles/particles.hpp"
#include "plamn/plamn_core.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/core/data/grid/test_layout_fixtures.hpp"
#include "tst/plamn/core/data/particles/test_particles.hpp"

#include "damn/core/geometry/box_spans.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <type_traits>

namespace plamn::core
{

TEST(SoAChunkedWinTS, appendedParticlesReachTheirCellsTile)
{
    auto constexpr static dim  = std::size_t{2};
    auto constexpr static opts = SimOpts{.dimension = dim, .layout_mode = LayoutMode::SoAChunked};
    using Layout_t             = PLAMN_Types<opts>::Hybrid::Layout_t;
    using Tiled_t              = Particles<ParticlesOptions{dim, LayoutMode::SoAChunkedWinTS}>;

    Layout_t const layout = *TestLayout<Layout_t>{std::uint32_t{20}};
    auto ps               = make_particles<Tiled_t>(layout);
    std::size_t n         = 0;
    damn::core::for_each_point(layout.cells, [&](auto const& point) {
        Particle<dim> p;
        p.weight() = 1;
        for (std::size_t d = 0; d < dim; ++d)
        {
            p.iCell()[d] = point[d];
            p.delta()[d] = .5;
        }
        ps.push_back(p);
        ++n;
    });
    EXPECT_EQ(ps.size(), n);

    // each tile: SoAChunked over its cells, every particle in its own cell's chunk once sorted
    std::size_t seen = 0;
    for (auto& tile : ps())
    {
        auto& inner = tile();
        static_assert(std::decay_t<decltype(inner)>::layout_mode == LayoutMode::SoAChunked);
        inner.sort();
        ASSERT_TRUE(inner.sorted());
        damn::core::for_each_point(*tile, [&](auto const& cell) {
            auto const [b, size] = inner.cell_range(cell);
            EXPECT_EQ(size, 1u) << "a particle a cell";
            for (std::size_t i = b; i < b + size; ++i)
            {
                auto const p = inner.copy(i, cell);
                for (std::size_t d = 0; d < dim; ++d)
                    EXPECT_EQ(p.iCell()[d], cell[d]);
                ++seen;
            }
        });
    }
    EXPECT_EQ(seen, n);
}

// every particle one cell along x (crossers as a push records them): each tile keeps its own,
//  the others reach the tile of their new cell, the last column leaves the box
TEST(SoAChunkedWinTS, crossersReachTheirNewTileOrLeave)
{
    auto constexpr static dim  = std::size_t{2};
    auto constexpr static opts = SimOpts{.dimension = dim, .layout_mode = LayoutMode::SoAChunked};
    using Layout_t             = PLAMN_Types<opts>::Hybrid::Layout_t;
    using Tiled_t              = Particles<ParticlesOptions{dim, LayoutMode::SoAChunkedWinTS}>;
    using Cell_t               = std::array<int, dim>;

    Layout_t const layout = *TestLayout<Layout_t>{std::uint32_t{20}};
    auto const& box       = layout.cells;
    auto const id_of      = [](auto const& c) { return 1. + c[0] * 1000 + c[1]; };
    auto ps               = make_particles<Tiled_t>(layout);
    damn::core::for_each_point(box, [&](auto const& point) {
        Particle<dim> p;
        p.iCell()  = {point[0], point[1]};
        p.weight() = id_of(p.iCell());
        p.delta()  = {.5, .5};
        ps.push_back(p);
    });
    ASSERT_GT(ps().size(), 1u) << "several tiles";

    for (auto& tile : ps())
    {
        auto& inner = tile();
        inner.sort();
        inner.begin_crossers();
        damn::core::for_each_point(*tile, [&](auto const& cell) {
            auto const [b, size] = inner.cell_range(cell);
            Cell_t const from{cell[0], cell[1]}, to{cell[0] + 1, cell[1]};
            for (std::size_t i = b; i < b + size; ++i)
                inner.add_crosser(i, from, to);
        });
    }
    std::size_t left = 0;
    ps.resettle([&](auto const& cell) { return isIn(cell, box); },
                [&](auto const& p) {
                    EXPECT_EQ(p.iCell()[0], box.upper[0] + 1);
                    ++left;
                });
    EXPECT_EQ(left, static_cast<std::size_t>(box.shape()[1]));
    EXPECT_EQ(ps.size(), box.size() - left);

    for (auto& tile : ps())
    {
        auto& inner = tile();
        damn::core::for_each_point(*tile, [&](auto const& cell) {
            auto const [b, size] = inner.cell_range(cell);
            if (cell[0] == box.lower[0])
            {
                EXPECT_EQ(size, 0u);
                return;
            }
            ASSERT_EQ(size, 1u);
            Cell_t const from{cell[0] - 1, cell[1]};
            EXPECT_EQ(inner.copy(b, cell).weight(), id_of(from));
        });
    }
}

} // namespace plamn::core

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
