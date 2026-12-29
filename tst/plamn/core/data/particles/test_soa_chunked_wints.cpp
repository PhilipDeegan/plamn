// SoAChunkedWinTS: tiles of SoAChunked particles (windows on the patch's untiled fields), the
//  container alone: particles appended reach their cell's tile, each tile sorted into chunks

#include "plamn/core/data/particles/particles.hpp"
#include "plamn/plamn_core.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/core/data/grid/test_layout_fixtures.hpp"
#include "tst/plamn/core/data/particles/test_particles.hpp"

#include "damn/core/geometry/box_spans.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <vector>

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

// a regrid's last transfer from an old patch (adopt): the new patch's tiles reuse the old tiles'
//  arrays where they share cells, keeping their own gap settings, every particle of the shared
//  box arrives once in the tile owning its cell, those out of it are dropped
TEST(SoAChunkedWinTS, adoptReusesOldTilesAndPlacesEveryParticle)
{
    auto constexpr static dim  = std::size_t{2};
    auto constexpr static opts = SimOpts{.dimension = dim, .layout_mode = LayoutMode::SoAChunked};
    using Layout_t             = PLAMN_Types<opts>::Hybrid::Layout_t;
    using Tiled_t              = Particles<ParticlesOptions{dim, LayoutMode::SoAChunkedWinTS}>;
    using Box_t                = damn::core::Box<int, dim>;

    Box_t const old_box{{0, 0}, {19, 19}}, new_box{{5, 0}, {24, 19}};
    auto const shared = *(old_box * new_box);
    // a particle a cell, its weight its id (1 + its cell's flat index in old_box: never 0, a gap)
    auto const id = [&](auto const& cell) { return 1. + cell[0] * 20 + cell[1]; };

    auto old = make_particles<Tiled_t>(*TestLayout<Layout_t>{old_box});
    damn::core::for_each_point(old_box, [&](auto const& cell) {
        Particle<dim> p;
        p.weight() = id(cell);
        for (std::size_t d = 0; d < dim; ++d)
            p.iCell()[d] = cell[d], p.delta()[d] = .5;
        old.push_back(p);
    });
    old.sort();
    std::vector<double const*> old_storage;
    for (auto& tile : old())
        old_storage.push_back(std::get<0>(tile().as_tuple()).data());

    auto fresh = make_particles<Tiled_t>(*TestLayout<Layout_t>{new_box});
    old.set_slack(.2, old_box);
    fresh.set_slack(.2, new_box);
    fresh.adopt(old, shared);

    EXPECT_EQ(fresh.size(), shared.size());
    std::size_t seen = 0, reused = 0;
    for (auto& tile : fresh())
    {
        auto& inner = tile();
        ASSERT_TRUE(inner.sorted());
        reused += std::ranges::count(old_storage, std::get<0>(inner.as_tuple()).data());
        EXPECT_EQ(inner.slack_settings().domain, *(*tile * new_box)); // its own gaps, reused or not
        damn::core::for_each_point(*tile, [&](auto const& cell) {
            auto const [b, size] = inner.cell_range(cell);
            EXPECT_EQ(size, isIn(damn::core::Point<int, dim>{cell}, shared) ? 1u : 0u);
            for (std::size_t i = b; i < b + size; ++i, ++seen)
                EXPECT_EQ(inner.copy(i, cell).weight(), id(cell));
        });
    }
    EXPECT_EQ(seen, shared.size()); // each once, in its own tile (its core)
    EXPECT_GT(reused, 0u);          // an old tile's array reused
}

} // namespace plamn::core

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
