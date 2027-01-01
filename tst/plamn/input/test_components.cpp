// components made from their input DAOs (doc/input.md): what each takes from its DAO, and the
//  values each refuses

#include "plamn/core/numerics/ohm/ohm.hpp"

#include "plamn/amr/tagging.hpp"

#include "plamn/input/ohm.hpp"
#include "plamn/input/profiles.hpp"
#include "plamn/input/simulation.hpp"
#include "plamn/input/time_stepper.hpp"
#include "plamn/load_balancer/load_balancer.hpp"
#include "plamn/timestepper/timestepper.hpp"

#include "damn/core/memory/span.hpp"

#include "mkn/kul/span.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

namespace
{
using namespace plamn::input;
using plamn::core::OhmInfo;
using plamn::load_balancer::LoadBalancer;
using plamn::load_balancer::Spec;
using Mode  = TimeStepper::Mode;
using Steps = TimeStepper::Steps;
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
    auto const constant
        = plamn::timestepper::spec_from(constant_steps({.final_time = .5, .time_step_nbr = 10}));
    EXPECT_EQ(constant.mode, damn::amr::StepMode::constant);
    EXPECT_DOUBLE_EQ(constant.dt, .05); // derived
    EXPECT_EQ(constant.step_count, 10);
    EXPECT_EQ(constant.final_time, .5);

    TimeStepper const adaptive_input{
        .final_time = 1,
        .steps      = Steps::of<Mode::adaptive>({.cfl_wave = .4, .level0_dt_shrink_max = 10})};
    auto const adaptive = plamn::timestepper::spec_from(adaptive_input);
    EXPECT_EQ(adaptive.mode, damn::amr::StepMode::adaptive);
    EXPECT_EQ(adaptive.level0_dt_shrink_max, 10);
    EXPECT_EQ(adaptive.next_dt, damn::amr::steps::adaptive::next_dt);
    auto const cfl = plamn::timestepper::cfl_from(adaptive_input);
    EXPECT_EQ(cfl.wave, .4);
    EXPECT_EQ(cfl.particles, .5);

    EXPECT_THROW(std::ignore = plamn::timestepper::spec_from(
                     {.final_time = 1, .steps = Steps::of<Mode::adaptive>({})}),
                 std::runtime_error); // no cfl_wave
    EXPECT_THROW(std::ignore = constant_steps({.time_step = .1}),
                 std::runtime_error); // one of the three
    EXPECT_THROW(std::ignore = plamn::timestepper::spec_from(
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
    EXPECT_TRUE(balancer.schedule.check.has_value());
    EXPECT_EQ(balancer.log.path, "d.log");
    EXPECT_EQ(balancer.log.every, 3);
    EXPECT_FALSE(LoadBalancer<2>::from(sim, false).schedule.check.has_value());
    sim.load_balancing = LoadBalancing{.next_rebalance = 0};
    EXPECT_FALSE(LoadBalancer<2>::from(sim, true).schedule.check.has_value());
    sim.decomposition.every = -1;
    EXPECT_THROW(std::ignore = LoadBalancer<2>::from(sim, true), std::runtime_error);
}

// a C++ input's profiles (input/profiles.hpp): f at each point, its arity the dimension
TEST(Components, profilesOfOnePoint)
{
    using Coordinate = plamn::initializer::Coordinate;
    std::vector<double> const xs{0., 1., 2.}, ys{10., 20., 30.};
    std::array const xy{Coordinate{xs}, Coordinate{ys}};

    auto const sum = plamn::input::profile([](double const x, double const y) { return x + y; });
    EXPECT_FALSE(sum.python);
    auto const values = sum.function(xy);
    ASSERT_EQ(values->size(), 3u);
    for (std::size_t i = 0; i < 3; ++i)
        EXPECT_EQ((*values)[i], xs[i] + ys[i]);

    auto const one   = plamn::input::constant(4.);
    auto const fours = one.function(xy);
    ASSERT_EQ(fours->size(), 3u);
    EXPECT_EQ((*fours)[2], 4.);

    // a profile of x alone called with x and y: the dimension is not its arity
    auto const of_x = plamn::input::profile([](double const x) { return x; });
    EXPECT_THROW((void)of_x.function(xy), std::runtime_error);
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

// the tagged quantities (none: B at threshold); lohner's parameters one per quantity
TEST(Components, taggingFromItsInput)
{
    namespace pa     = plamn::amr;
    auto const plain = pa::tagging_from({.threshold = .2}, 4);
    ASSERT_EQ(plain.quantities.size(), 1u);
    EXPECT_EQ(plain.quantities[0].components, (std::vector<std::string>{"B_x", "B_y", "B_z"}));
    EXPECT_EQ(plain.quantities[0].threshold, .2);
    EXPECT_EQ(plain.denoise, 4);
    EXPECT_TRUE(std::holds_alternative<pa::DefaultCriterion>(plain.criterion));

    damn::input::Tagging lohner{.method     = "lohner-per-direction",
                                .quantities = {{.name = "Bx", .parameters = {{"reltol", .02}}},
                                               {.name = "By", .parameters = {{"reltol", .02}}}}};
    auto const l = pa::tagging_from(lohner, 0);
    EXPECT_EQ(l.quantities.size(), 2u);
    EXPECT_EQ(std::get<pa::LohnerCriterion>(l.criterion).reltol, .02);
    EXPECT_EQ(std::get<pa::LohnerCriterion>(l.criterion).abstol, 1e-8); // its default

    lohner.quantities[1].parameters[0].value = .03;
    EXPECT_THROW(std::ignore = pa::tagging_from(lohner, 0), std::runtime_error); // one reltol
    EXPECT_THROW(std::ignore = pa::tagging_from({.method = "gradient-scale"}, 0),
                 std::runtime_error);
}
