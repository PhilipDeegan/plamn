// the simulation's clusters from its dict (simulation/clusters), and the patches each groups

#include "plamn/initializer/data_provider.hpp"

#include "plamn/core/data/clusters.hpp"

#include "plamn/simulator/clusters.hpp"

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
    using core::ClustersMode;
    using core::ClustersSpec;
    using Box2 = damn::core::Box<int, 2>;

    // the clusters of a 4 x 4 level of 8 cell patches, its lower corner at -16 (negative indices)
    std::size_t clusters_of(ClustersSpec const* const spec)
    {
        std::set<core::ClusterKey<2>> keys;
        std::size_t i = 0;
        for (int x = -2; x < 2; ++x)
            for (int y = -2; y < 2; ++y, ++i)
            {
                Box2 const box{{8 * x, 8 * y}, {8 * x + 7, 8 * y + 7}};
                keys.insert(core::cluster_key(spec, box, i));
            }
        return keys.size();
    }
} // namespace

TEST(Clusters, noTreeIsAPatchEach)
{
    initializer::Dict sim;
    auto const spec = clusters_from(sim);
    EXPECT_EQ(spec.mode, ClustersMode::patch);
    EXPECT_EQ(clusters_of(&spec), 16u);
    EXPECT_EQ(clusters_of(nullptr), 16u);
}

TEST(Clusters, theTreesModeIsActive)
{
    initializer::Dict sim;
    sim["clusters"]["mode"]           = std::string{"blocks"};
    sim["clusters"]["blocks"]["side"] = 2;
    auto spec                         = clusters_from(sim);

    EXPECT_EQ(spec.mode, ClustersMode::blocks);
    EXPECT_EQ(spec.get<ClustersMode::blocks>().side, 2u);
    EXPECT_EQ(clusters_of(&spec), 4u); // 2 x 2 patches each, across 0 too
    EXPECT_EQ(clusters_of(&spec.select("all")), 1u);
    EXPECT_EQ(clusters_of(&spec.select("patch")), 16u);

    spec.set<ClustersMode::blocks>({.side = 1});
    EXPECT_EQ(clusters_of(&spec), 16u);
}

TEST(Clusters, unknownModesAndMissingTreesThrow)
{
    initializer::Dict sim;
    sim["clusters"]["mode"] = std::string{"blocks"};
    EXPECT_THROW(clusters_from(sim), std::runtime_error);
    sim["clusters"]["blocks"]["side"] = 0;
    EXPECT_THROW(clusters_from(sim), std::runtime_error);
    sim["clusters"]["mode"] = std::string{"spiral"};
    EXPECT_THROW(clusters_from(sim), std::exception);
}

} // namespace plamn

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
