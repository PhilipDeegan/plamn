// regrid mode auto's rules (inc/plamn/amr/regrid_auto.hpp): which tags ask for a regrid, and its
//  root, on a 1D level 0 of cells [0, 39] with a level 1 over [10, 19] (in level 0's cells)

#include "plamn/amr/regrid_auto.hpp"

#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"

#include "gtest/gtest.h"

#include <optional>
#include <vector>

namespace
{
using plamn::amr::first_to_rebuild;
using plamn::amr::LevelProbe;
using plamn::amr::probe;
using Box_t   = damn::core::Box<int, 1>;
using Point_t = damn::core::Point<int, 1>;

std::vector<Point_t> at(std::vector<int> const& cells)
{
    std::vector<Point_t> out;
    for (auto const c : cells)
        out.push_back(Point_t{c});
    return out;
}

// level 0: the whole domain, its finer level over [10, 19]
plamn::amr::ProbeRegions<1> level0()
{
    return {.level  = {Box_t{{0}, {39}}},
            .domain = Box_t{{0}, {39}},
            .finer  = std::vector<Box_t>{Box_t{{10}, {19}}},
            .shifts = {Point_t{0}}};
}

// level 1 (cells [20, 39], level 0's [10, 19]) in a domain of 80 cells, a nesting buffer of 2,
//  no finer level
plamn::amr::ProbeRegions<1> level1()
{
    return {.level = {Box_t{{20}, {39}}}, .domain = Box_t{{0}, {79}}, .nesting_buffer = 2};
}
} // namespace

TEST(RegridAuto, probe)
{
    auto const inside = probe(at({12, 15}), level0());
    EXPECT_TRUE(inside.tagged);
    EXPECT_FALSE(inside.outside_finer);
    EXPECT_FALSE(inside.near_edge); // level 0: no nesting margin

    EXPECT_TRUE(probe(at({12, 25}), level0()).outside_finer); // 25: past level 1
    EXPECT_FALSE(probe(at({}), level0()).tagged);

    auto const margin = probe(at({38}), level1()); // within 2 of the level's edge at 39
    EXPECT_TRUE(margin.near_edge);
    EXPECT_FALSE(margin.tagged); // counted apart
    EXPECT_TRUE(probe(at({30}), level1()).tagged);
    EXPECT_FALSE(probe(at({30}), level1()).near_edge);

    auto edge  = level1(); // at the domain's edge: no margin there
    edge.level = {Box_t{{0}, {19}}};
    EXPECT_FALSE(probe(at({0}), edge).near_edge);

    auto periodic   = level0(); // level 1's image across the periodic boundary holds 35
    periodic.finer  = std::vector<Box_t>{Box_t{{-5}, {4}}};
    periodic.shifts = {Point_t{0}, Point_t{40}};
    EXPECT_FALSE(probe(at({35}), periodic).outside_finer);
}

// levels 0 and 1 of a hierarchy that may have 3: probes of levels 0 and 1, the finest level 1
TEST(RegridAuto, rules)
{
    LevelProbe const covered{.tagged = true}, outside{.tagged = true, .outside_finer = true},
        none{}, margin{.tagged = true, .near_edge = true};
    EXPECT_EQ(first_to_rebuild({covered, none}, 0, 1), std::nullopt); // kept
    EXPECT_EQ(first_to_rebuild({outside, none}, 0, 1), 0);            // 1: edge
    EXPECT_EQ(first_to_rebuild({covered, margin}, 0, 1), 0);          // 2: ratchet
    EXPECT_EQ(first_to_rebuild({none, none}, 0, 1), 0);               // 3: level 1 goes
    EXPECT_EQ(first_to_rebuild({covered, covered}, 0, 1), 1);         // 4: a new level 2
    EXPECT_EQ(first_to_rebuild({covered}, 1, 1), 1);                  // offered by level 1
    EXPECT_EQ(first_to_rebuild({LevelProbe{.near_edge = true}}, 1, 1),
              std::nullopt); // tags only in its own margin: nothing a level 2 could cover
    EXPECT_EQ(first_to_rebuild({covered}, 0, 0), 0); // a new level 1
    EXPECT_EQ(first_to_rebuild({none}, 0, 0), std::nullopt);
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
