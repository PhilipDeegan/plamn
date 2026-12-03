// a level's patches as their tiles, and each tile's place in a field's slice per centering
//  (models/level_tile_set.hpp)

#include "plamn/core/data/grid/layout.hpp"
#include "plamn/core/models/quantities/quantity.hpp"

#include "plamn/models/level_tile_set.hpp"

#include "damn/core/geometry/box.hpp"

#include "mkn/kul/math.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace plamn::models
{
namespace
{
    std::uint32_t constexpr gw = 2;

    template<std::size_t dim>
    using Box_t = damn::core::Box<int, dim>;

    std::vector<Box_t<2>> patches_2d()
    {
        return {Box_t<2>{{0, 0}, {9, 9}}, Box_t<2>{{10, 0}, {49, 29}}, Box_t<2>{{0, 30}, {63, 63}}};
    }

    std::size_t cells(auto const& box)
    {
        return mkn::kul::math::product(box.shape(), std::size_t{1});
    }

    // each patch's tiles cover it, one after another in its slice, aligned, the slice their sum
    template<std::size_t dim, bool tiled>
    void check(LevelTileSet<dim, tiled> const& set, std::vector<Box_t<dim>> const& patches)
    {
        using Set = LevelTileSet<dim, tiled>;
        ASSERT_EQ(set.patches(), patches.size());
        for (std::size_t p = 0; p < patches.size(); ++p)
        {
            auto const tiles = set.tiles(p);
            ASSERT_GT(tiles.size(), 0u);
            std::size_t covered = 0;
            for (auto const& tile : tiles)
            {
                EXPECT_TRUE(damn::core::isIn(tile.lower, patches[p])
                            and damn::core::isIn(tile.upper, patches[p]));
                covered += cells(tile);
            }
            EXPECT_EQ(covered, cells(patches[p])); // the tiler's tiles do not overlap

            for (std::size_t c = 0; c < Set::n_centerings; ++c)
            {
                auto const centering = Set::centering_of(c);
                EXPECT_EQ(Set::index_of(centering), c);
                auto const offsets = set.offsets(centering, p);
                ASSERT_EQ(offsets.size(), tiles.size());
                std::size_t at = 0;
                for (std::size_t t = 0; t < tiles.size(); ++t)
                {
                    EXPECT_EQ(offsets[t], at);
                    EXPECT_EQ(offsets[t] % Set::align, 0u);
                    auto const n = mkn::kul::math::product(
                        core::alloc_shape(tiles[t], centering, gw), std::size_t{1});
                    at += (n + Set::align - 1) / Set::align * Set::align;
                }
                EXPECT_EQ(set.slice(centering, p), at);
            }
        }
    }
} // namespace

TEST(LevelTileSet, untiled_a_patch_is_its_one_box)
{
    auto const patches = patches_2d();
    LevelTileSet<2, false> const set{patches, gw};
    check(set, patches);
    for (std::size_t p = 0; p < patches.size(); ++p)
    {
        ASSERT_EQ(set.tiles(p).size(), 1u);
        EXPECT_EQ(set.tiles(p)[0], patches[p]);
    }
}

TEST(LevelTileSet, tiled_the_patches_tiles_in_order)
{
    auto const patches = patches_2d();
    LevelTileSet<2, true> const set{patches, gw};
    check(set, patches);
    EXPECT_GT(set.tiles(2).size(), 1u); // 64x64 cells: more than one tile
}

TEST(LevelTileSet, three_dimensions)
{
    std::vector const patches{Box_t<3>{{0, 0, 0}, {15, 15, 15}}, Box_t<3>{{16, 0, 0}, {47, 23, 9}}};
    check(LevelTileSet<3, true>{patches, gw}, patches);
    check(LevelTileSet<3, false>{patches, gw}, patches);
}

TEST(LevelTileSet, no_patches)
{
    LevelTileSet<1, true> const set{{}, gw};
    EXPECT_EQ(set.patches(), 0u);
}

} // namespace plamn::models


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
