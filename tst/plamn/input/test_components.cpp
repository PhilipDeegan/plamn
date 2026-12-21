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

// none given: the defaults, no rebalances; given: the rebalances with tagging only
TEST(Components, loadBalancerFromItsInput)
{
    EXPECT_FALSE(Spec::from(std::nullopt, true).active);
    EXPECT_EQ(Spec::from(std::nullopt, true).partition, "levels");

    LoadBalancing const lb{.active = true, .tolerance = .1, .partition = "aligned", .spill = .2};
    auto const tagged = Spec::from(lb, true);
    EXPECT_TRUE(tagged.active);
    EXPECT_EQ(tagged.tolerance, .1);
    EXPECT_EQ(tagged.partition, "aligned");
    EXPECT_EQ(tagged.spill, .2);
    EXPECT_FALSE(Spec::from(lb, false).active);
    EXPECT_EQ(Spec::from(lb, false).partition, "aligned");

    for (auto const& refused : {LoadBalancing{.partition = "rows"}, LoadBalancing{.mode = "cells"},
                                LoadBalancing{.tolerance = 1.5}, LoadBalancing{.tolerance = -.1}})
        EXPECT_THROW(std::ignore = Spec::from(refused, true), std::runtime_error);

    Simulation sim{.load_balancing = lb, .decomposition = {.log = "d.log", .every = 3}};
    auto const balancer = LoadBalancer<2>::from(sim, true);
    EXPECT_TRUE(balancer.check.has_value());
    EXPECT_EQ(balancer.log.path, "d.log");
    EXPECT_EQ(balancer.log.every, 3);
    EXPECT_FALSE(LoadBalancer<2>::from(sim, false).check.has_value());
    sim.load_balancing.reset();
    EXPECT_FALSE(LoadBalancer<2>::from(sim, true).check.has_value());
    sim.decomposition.every = -1;
    EXPECT_THROW(std::ignore = LoadBalancer<2>::from(sim, true), std::runtime_error);
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
