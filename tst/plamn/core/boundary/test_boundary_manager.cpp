#include "plamn/core/def.hpp"
// an edge or corner takes its conditions from an adjacent face by direction (the highest) or by
//  boundary type (none < reflective < inflow < open)

#include "plamn/core/boundary/boundary.hpp"
#include "plamn/core/boundary/boundary_defs.hpp"
#include "plamn/core/models/quantities/mhd_quantities.hpp"

#include "plamn/input/boundaries.hpp"

#include "damn/input/grid.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace plamn::core
{
namespace
{
    std::size_t constexpr dimension    = 3;
    std::size_t constexpr NUM_3D_EDGES = 12;
    std::size_t constexpr NUM_3D_NODES = 8;
    using boundary_manager_type        = BoundaryManager<MHDQuantity>;

    input::Boundaries boundaries(std::array<std::optional<BoundaryType>, 6> const& types)
    {
        input::Boundaries in;
        for (std::size_t i = 0; i < types.size(); ++i)
            if (types[i])
                in[static_cast<BoundaryLocation>(i)] = input::Boundary{.type = *types[i]};
        return in;
    }

    boundary_manager_type createBoundaryManager()
    {
        using enum BoundaryType;
        return boundary_manager_type{
            boundaries({None, None, Reflective, Reflective, Open, Open}), {}, {}};
    }

    // the master's type is at least each adjacent face's
    template<typename Location>
    void expectMasterHasHighestType(boundary_manager_type const& bm, Location const location)
    {
        auto const* masterBoundary = bm.boundary(bm.master(location));
        ASSERT_NE(masterBoundary, nullptr);
        for (auto const loc : adjacent_locations(location))
        {
            auto const* adjacentBoundary = bm.boundary(loc);
            ASSERT_NE(adjacentBoundary, nullptr);
            EXPECT_TRUE(masterBoundary->type >= adjacentBoundary->type);
        }
    }
} // namespace

TEST(BoundaryManager, hasPriorityPolicyByDirection)
{
    auto bm     = createBoundaryManager();
    bm.priority = boundary_manager_type::Priority::ByDirection;

    for (std::size_t i = 0; i < NUM_3D_EDGES; ++i)
    {
        auto const codim2loc = static_cast<Codim2BoundaryLocation>(i);
        EXPECT_EQ(bm.master(codim2loc), adjacent_locations(codim2loc)[1]);
    }

    for (std::size_t i = 0; i < NUM_3D_NODES; ++i)
    {
        auto const codim3loc = static_cast<Codim3BoundaryLocation>(i);
        EXPECT_EQ(bm.master(codim3loc), adjacent_locations(codim3loc)[2]);
    }
}

TEST(BoundaryManager, hasPriorityPolicyByBoundaryTypes)
{
    auto bm     = createBoundaryManager();
    bm.priority = boundary_manager_type::Priority::ByBoundaryType;

    for (std::size_t i = 0; i < NUM_3D_EDGES; ++i)
        expectMasterHasHighestType(bm, static_cast<Codim2BoundaryLocation>(i));

    for (std::size_t i = 0; i < NUM_3D_NODES; ++i)
        expectMasterHasHighestType(bm, static_cast<Codim3BoundaryLocation>(i));
}


namespace
{
    damn::input::Grid grid(std::vector<bool> const& periodic)
    {
        return {.cells    = std::vector<int>(periodic.size(), 10),
                .dl       = std::vector<double>(periodic.size(), 1.),
                .periodic = periodic};
    }
    auto constexpr none = std::nullopt;
} // namespace

TEST(InputBoundaries, acceptsDeclaredPhysicalFaces)
{
    using enum BoundaryType;
    EXPECT_NO_THROW(
        input::check(boundaries({Open, Open, none, none, none, none}), grid({false, true, true})));
}

TEST(InputBoundaries, acceptsAllPeriodic)
{
    EXPECT_NO_THROW(input::check(input::Boundaries{}, grid({true, true, true})));
}

TEST(InputBoundaries, throwsWhenPhysicalFaceMissing)
{
    // physical x, but only xlower declared -> xupper missing
    EXPECT_THROW(input::check(boundaries({BoundaryType::Open, none, none, none, none, none}),
                              grid({false, true, true})),
                 std::runtime_error);
}

TEST(InputBoundaries, throwsWhenPhysicalFaceIsNone)
{
    using enum BoundaryType;
    EXPECT_THROW(
        input::check(boundaries({Open, None, none, none, none, none}), grid({false, true, true})),
        std::runtime_error);
}

// a face past the grid's dimension, an inflow's state without an inflow, an inflow without
TEST(InputBoundaries, refused)
{
    using enum BoundaryType;
    EXPECT_THROW(input::check(boundaries({none, none, none, none, Open, Open}), grid({true})),
                 std::runtime_error);
    auto stated            = boundaries({Open, Open, none, none, none, none});
    stated.x.lower->inflow = input::Inflow{.density = 1};
    EXPECT_THROW(input::check(stated, grid({false})), std::runtime_error);
    auto stateless = boundaries({SuperMagnetofastInflow, Open, none, none, none, none});
    EXPECT_THROW(input::check(stateless, grid({false})), std::runtime_error);
    stateless.x.lower->inflow = input::Inflow{.density = 1, .pressure = 1};
    EXPECT_NO_THROW(input::check(stateless, grid({false})));
}

} // namespace plamn::core

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
