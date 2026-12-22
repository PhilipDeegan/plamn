// components made from their input DAOs (doc/input.md): what each takes from its DAO, and the
//  values each refuses

#include "plamn/core/numerics/ohm/ohm.hpp"

#include "plamn/input/ohm.hpp"
#include "plamn/input/simulation.hpp"
#include "plamn/input/time_stepper.hpp"
#include "plamn/load_balancer/load_balancer.hpp"
#include "plamn/timestepper/timestepper.hpp"

#include "gtest/gtest.h"

#include <cmath>
#include <optional>
#include <stdexcept>
#include <tuple>

namespace
{
using namespace plamn::input;
using plamn::core::OhmInfo;
using plamn::load_balancer::LoadBalancer;
using plamn::load_balancer::Spec;
using TimeSpec = plamn::timestepper::Spec;
using Mode     = TimeStepper::Mode;
using Steps    = TimeStepper::Steps;
} // namespace

TEST(Components, ohmFromItsInput)
{
    auto const info = OhmInfo::FROM(
        {.resistivity = .1, .hyper_resistivity = .2, .hyper_mode = Ohm::HyperMode::spatial});
    EXPECT_EQ(info.eta, .1);
    EXPECT_EQ(info.nu, .2);
    EXPECT_EQ(info.hyper_mode, Ohm::HyperMode::spatial);

    EXPECT_THROW(std::ignore = OhmInfo::FROM({.resistivity = -1}), std::runtime_error);
    EXPECT_THROW(std::ignore = OhmInfo::FROM({.hyper_resistivity = std::nan("")}),
                 std::runtime_error);
    EXPECT_THROW(std::ignore = OhmInfo::FROM({.hyper_mode = Ohm::HyperMode::count}),
                 std::runtime_error);
}

TEST(Components, timestepperFromItsInput)
{
    auto const constant = TimeSpec::FROM(constant_steps({.final_time = .5, .time_step_nbr = 10}));
    EXPECT_EQ(constant.mode, Mode::constant);
    EXPECT_DOUBLE_EQ(constant.dt, .05); // derived
    EXPECT_EQ(constant.step_count, 10);
    EXPECT_EQ(constant.final_time, .5);

    auto const adaptive = TimeSpec::FROM(
        {.final_time = 1,
         .steps      = Steps::of<Mode::adaptive>({.cfl_wave = .4, .level0_dt_shrink_max = 10})});
    EXPECT_EQ(adaptive.mode, Mode::adaptive);
    EXPECT_EQ(adaptive.cfl.wave, .4);
    EXPECT_EQ(adaptive.cfl.particles, .5);
    EXPECT_EQ(adaptive.level0_dt_shrink_max, 10);
    EXPECT_EQ(adaptive.next_dt, plamn::timestepper::adaptive::next_dt); // the mode's functions

    EXPECT_THROW(std::ignore
                 = TimeSpec::FROM({.final_time = 1, .steps = Steps::of<Mode::adaptive>({})}),
                 std::runtime_error); // no cfl_wave
    EXPECT_THROW(std::ignore = constant_steps({.time_step = .1}),
                 std::runtime_error); // one of the three
    EXPECT_THROW(std::ignore = TimeSpec::FROM(
                     {.final_time = 1,
                      .steps = Steps::of<Mode::constant>({.time_step = .1, .time_step_nbr = 3})}),
                 std::runtime_error); // built whole, still checked: 3 steps of .1 are not 1
}

// not registered: on with a hybrid level 0, the defaults; registered: off with no cadence; an MHD
//  level 0: off
TEST(Components, loadBalancerFromItsInput)
{
    Decomposition const levels{};
    auto const fallback = Spec::from(std::nullopt, levels, true);
    EXPECT_TRUE(fallback.active);
    EXPECT_EQ(fallback.mode, "nppc");
    EXPECT_EQ(fallback.tolerance, .05);
    EXPECT_EQ(fallback.partition, "levels");
    EXPECT_FALSE(Spec::from(std::nullopt, levels, false).active); // MHD level 0

    EXPECT_FALSE(Spec::from(LoadBalancing{.automatic = true, .next_rebalance = 0}, levels, true)
                     .active); // opted out, automatic
    EXPECT_FALSE(Spec::from(LoadBalancing{.automatic = false, .every = 0}, levels, true)
                     .active); // opted out, by cadence (on_init alone: no)
    EXPECT_TRUE(Spec::from(LoadBalancing{.automatic = false, .every = 5}, levels, true).active);

    Decomposition const aligned{.partition = "aligned", .spill = .2};
    auto const given = Spec::from(LoadBalancing{.tolerance = .1}, aligned, true);
    EXPECT_TRUE(given.active);
    EXPECT_EQ(given.tolerance, .1);
    EXPECT_EQ(given.partition, "aligned");
    EXPECT_EQ(given.spill, .2);
    EXPECT_EQ(Spec::from(LoadBalancing{}, aligned, false).partition, "aligned"); // not rebalancing

    for (auto const& refused : {LoadBalancing{.mode = "cells"}, LoadBalancing{.tolerance = 1.5},
                                LoadBalancing{.tolerance = -.1}})
        EXPECT_THROW(std::ignore = Spec::from(refused, levels, true), std::runtime_error);
    EXPECT_THROW(std::ignore = Spec::from(std::nullopt, {.partition = "rows"}, true),
                 std::runtime_error);

    Simulation sim{.decomposition = {.log = "d.log", .every = 3}};
    auto const balancer = LoadBalancer<2>::from(sim, true);
    EXPECT_TRUE(balancer.check.has_value());
    EXPECT_EQ(balancer.log.path, "d.log");
    EXPECT_EQ(balancer.log.every, 3);
    EXPECT_FALSE(LoadBalancer<2>::from(sim, false).check.has_value());
    sim.load_balancing = LoadBalancing{.next_rebalance = 0};
    EXPECT_FALSE(LoadBalancer<2>::from(sim, true).check.has_value());
    sim.decomposition.every = -1;
    EXPECT_THROW(std::ignore = LoadBalancer<2>::from(sim, true), std::runtime_error);
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
