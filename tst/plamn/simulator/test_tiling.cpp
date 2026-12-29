// the simulation's tiling from its dict (simulation/tiling, input/dict/execution.hpp), and level
// tile sets cut by it

#include "plamn/initializer/data_provider.hpp"

#include "plamn/core/data/particles/particles.hpp"
#include "plamn/plamn_core.hpp"

#include "plamn/models/level_tile_set.hpp"

#include "plamn/input/dict/execution.hpp"
#include "plamn/input/dict/reader.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/core/data/grid/test_layout_fixtures.hpp"

#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/geometry/box.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace plamn
{
namespace
{
    // the dict's tiling (input/dict/execution.hpp), its active mode's DAO held and valid, as the
    //  setup's input::check
    auto tiling_from(initializer::Dict& root)
    {
        input::dict::Reader reader{root};
        auto spec = input::dict::tiling(reader);
        spec([](auto const& dao) { dao.validate(); });
        return spec;
    }

    using damn::core::TilingMode;

    std::size_t tiles_of(damn::core::TilingSpec const& spec)
    {
        using Tiles = models::LevelTileSet<{.dim = 3, .tiled = true}>;
        damn::core::Box<int, 3> const box{{0, 0, 0}, {14, 14, 14}};
        return Tiles{{box}, 2, Tiles::default_padding, spec}.tiles(0).size();
    }
} // namespace

TEST(Tiling, noTreeIsGreedy)
{
    initializer::Dict root;
    auto const spec = tiling_from(root);
    EXPECT_EQ(spec.mode, TilingMode::greedy);
}

TEST(Tiling, theTreesModeIsActiveAndEveryModeGivenHeld)
{
    initializer::Dict root;
    auto& sim                             = root["simulation"];
    sim["tiling"]["mode"]                 = std::string{"count"};
    sim["tiling"]["count"]["counts"]      = std::vector<int>{2, 3};
    sim["tiling"]["fit"]["max_tile_size"] = std::vector<int>{5};
    auto spec                             = tiling_from(root);

    EXPECT_EQ(spec.mode, TilingMode::count);
    EXPECT_EQ(spec.get<TilingMode::count>().counts, (std::array<std::size_t, 3>{2, 3, 3}));
    EXPECT_EQ(tiles_of(spec), 18u);
    EXPECT_EQ(tiles_of(spec.select("fit")), 27u); // 15 cells: 3 tiles of 5 each way
    EXPECT_FALSE(spec.holds<TilingMode::greedy>());
}

TEST(Tiling, greedyAxesFromTheTree)
{
    initializer::Dict root;
    auto& sim                             = root["simulation"];
    auto& greedy                          = sim["tiling"]["greedy"];
    sim["tiling"]["mode"]                 = std::string{"greedy"};
    greedy["min_tile_size"]               = 4;
    greedy["max_tile_size"]               = 5;
    greedy["min_patch_size_before_split"] = 8;
    greedy["greedy_axis"]                 = std::string{"y"};
    EXPECT_EQ(tiles_of(tiling_from(root)), 3u); // slabs
}

TEST(Tiling, aTiledParticleArrayIsCutAsItsLayoutsTiling)
{
    auto constexpr static opts = SimOpts{.dimension   = 3,
                                         .layout_mode = core::LayoutMode::AoSTS,
                                         .alloc_mode  = damn::AllocatorMode::CPU};
    using Layout_t             = core::PLAMN_Types<opts>::Hybrid::Layout_t;
    using Particles_t          = core::Particles<core::ParticlesOptions{
        3, core::LayoutMode::AoSTS, core::StorageMode::VECTOR, damn::AllocatorMode::CPU}>;

    auto const spec = damn::core::TilingSpec::of<TilingMode::count>({.counts = {3, 1, 2}});
    auto layout     = *TestLayout<Layout_t>{15};
    layout.tiling   = &spec;
    EXPECT_EQ(core::make_particles<Particles_t>(layout)().size(), 6u);

    layout.tiling = nullptr; // damn's default: greedy, 15 cells 10 + 5
    EXPECT_EQ(core::make_particles<Particles_t>(layout)().size(), 8u);
}

TEST(Tiling, anUnknownModeOrOneWithoutItsTreeThrows)
{
    initializer::Dict root;
    auto& sim             = root["simulation"];
    sim["tiling"]["mode"] = std::string{"fit"};
    EXPECT_THROW(tiling_from(root), std::runtime_error);
    sim["tiling"]["mode"] = std::string{"spiral"};
    EXPECT_THROW(tiling_from(root), std::exception);
}

} // namespace plamn

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
