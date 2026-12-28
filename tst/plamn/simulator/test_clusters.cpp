// the simulation's clusters from its dict (simulation/clusters, input/dict/execution.hpp), and the
// patches each groups

#include "plamn/initializer/data_provider.hpp"

#include "plamn/input/dict/execution.hpp"
#include "plamn/input/dict/reader.hpp"

#include "damn/core/data/clusters.hpp"
#include "damn/core/geometry/box.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <set>
#include <stdexcept>
#include <string>

namespace plamn
{
namespace
{
    // the dict's clusters (input/dict/execution.hpp), its active mode's DAO held and valid, as the
    //  setup's input::check
    auto clusters_from(initializer::Dict& root)
    {
        input::dict::Reader reader{root};
        auto spec = input::dict::clusters(reader);
        spec([](auto const& dao) { dao.validate(); });
        return spec;
    }

    using damn::core::ClustersMode;
    using damn::core::ClustersSpec;
    using Box2 = damn::core::Box<int, 2>;

    // the clusters of a 4 x 4 level of 8 cell patches, its lower corner at -16 (negative indices)
    std::size_t clusters_of(damn::core::ClustersSpec const* const spec)
    {
        std::set<damn::core::ClusterKey<2>> keys;
        std::size_t i = 0;
        for (int x = -2; x < 2; ++x)
            for (int y = -2; y < 2; ++y, ++i)
            {
                Box2 const box{{8 * x, 8 * y}, {8 * x + 7, 8 * y + 7}};
                keys.insert(damn::core::cluster_key(spec, box, i));
            }
        return keys.size();
    }
} // namespace

TEST(Clusters, noTreeIsAPatchEach)
{
    initializer::Dict root;
    auto const spec = clusters_from(root);
    EXPECT_EQ(spec.mode, damn::core::ClustersMode::patch);
    EXPECT_EQ(clusters_of(&spec), 16u);
    EXPECT_EQ(clusters_of(nullptr), 16u);
}

TEST(Clusters, theTreesModeIsActive)
{
    initializer::Dict root;
    auto& sim                          = root["simulation"];
    sim["clusters"]["mode"]            = std::string{"blocks"};
    sim["clusters"]["blocks"]["cells"] = 16;
    auto spec                          = clusters_from(root);

    EXPECT_EQ(spec.mode, damn::core::ClustersMode::blocks);
    EXPECT_EQ(spec.get<damn::core::ClustersMode::blocks>().cells, 16u);
    EXPECT_EQ(clusters_of(&spec), 4u); // 2 x 2 patches each, across 0 too
    EXPECT_EQ(clusters_of(&spec.select("all")), 1u);
    EXPECT_EQ(clusters_of(&spec.select("patch")), 16u);

    spec.set<damn::core::ClustersMode::blocks>({.cells = 8});
    EXPECT_EQ(clusters_of(&spec), 16u);
}

TEST(Clusters, unknownModesAndMissingTreesThrow)
{
    initializer::Dict root;
    auto& sim               = root["simulation"];
    sim["clusters"]["mode"] = std::string{"blocks"};
    EXPECT_THROW(clusters_from(root), std::runtime_error);
    sim["clusters"]["blocks"]["cells"] = 0;
    EXPECT_THROW(clusters_from(root), std::runtime_error);
    sim["clusters"]["blocks"]["cells"] = 8; // valid: the unknown mode alone refused
    sim["clusters"]["mode"]            = std::string{"spiral"};
    EXPECT_THROW(clusters_from(root), std::exception);
}

} // namespace plamn

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
