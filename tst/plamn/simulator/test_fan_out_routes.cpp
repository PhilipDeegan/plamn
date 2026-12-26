// fan_out's route among live simulators (simulator_setup.hpp's detail::install_fan_out): the
//  newest's in use, a simulator going takes only its own out (in any order), the newest left's
//  put back, never a gone one's; the pools' runner in order while scope timing is on

#include "plamn/simulator/simulator.hpp"

#include "damn/core/exec/fan_out.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <vector>

namespace plamn
{
namespace
{
    damn::core::FanOutTo route(std::size_t const tasks)
    {
        return {.tasks = tasks};
    }
    std::size_t in_use()
    {
        return damn::core::fan_out_to().tasks;
    }
} // namespace

TEST(FanOutRoutes, theNewestLiveSimulatorsInUse)
{
    int a = 0, b = 0, c = 0; // three simulators' owners
    detail::install_fan_out(&a, route(1));
    detail::install_fan_out(&b, route(2));
    EXPECT_EQ(in_use(), 2u);

    detail::remove_fan_out(&a); // the older goes first: the newer's stays
    EXPECT_EQ(in_use(), 2u);
    detail::install_fan_out(&c, route(3));
    detail::remove_fan_out(&c); // the newest goes: the one left's put back
    EXPECT_EQ(in_use(), 2u);
    detail::remove_fan_out(&a); // gone already: nothing changes
    EXPECT_EQ(in_use(), 2u);
    detail::remove_fan_out(&b);
    EXPECT_EQ(in_use(), 0u);
    EXPECT_EQ(damn::core::fan_out_to().run, nullptr);
}

TEST(FanOutRoutes, aSimulatorInstallingAgainKeepsOneRoute)
{
    int a = 0, b = 0;
    detail::install_fan_out(&a, route(1));
    detail::install_fan_out(&b, route(2));
    detail::install_fan_out(&a, route(4)); // a's again: now the newest
    EXPECT_EQ(in_use(), 4u);
    detail::remove_fan_out(&a);
    EXPECT_EQ(in_use(), 2u);
    detail::remove_fan_out(&b);
    EXPECT_EQ(in_use(), 0u);
}

TEST(FanOutRoutes, onThePoolsEveryTaskOnce)
{
    std::vector<int> hits(8, 0);
    auto const each = [&](std::size_t const t) { ++hits[t]; };
    detail::fan_out_on_pools(hits.size(),
                             {.fn = &each, .call = [](void const* fn, std::size_t const t) {
                                  (*static_cast<decltype(each) const*>(fn))(t);
                              }});
    for (auto const h : hits)
        EXPECT_EQ(h, 1);
}
} // namespace plamn

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
