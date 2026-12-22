#ifndef PLAMN_INPUT_TIME_STEPPER_HPP
#define PLAMN_INPUT_TIME_STEPPER_HPP

#include "plamn/input/def.hpp"

#include "damn/core/one_of.hpp"

#include "mkn/kul/dao.hpp"
#include "mkn/kul/limits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

// the simulation's time and how it steps (doc/input.md)
namespace plamn::input::time_stepper
{

// TimeStepper::Mode: declared ahead, its names before TimeStepper's Steps (a OneOf) needs them
enum class Mode : std::uint8_t { constant, adaptive };

} // namespace plamn::input::time_stepper


template<>
struct mkn::kul::dao::names<plamn::input::time_stepper::Mode>
{
    static constexpr std::string_view of[] = {"constant", "adaptive"};
};


namespace plamn::input
{

struct TimeStepper
{
    using Mode = time_stepper::Mode;

    // steps of one dt: time_step_nbr of them (constant_steps: from two of time_step,
    //  time_step_nbr and final_time)
    struct Constant
    {
        double time_step  = 1;
        int time_step_nbr = 0;

        static auto fields(auto& self)
        {
            namespace dao = mkn::kul::dao;
            return std::tuple{dao::kv{"time_step", self.time_step},
                              dao::kv{"time_step_nbr", self.time_step_nbr}};
        }
    };

    // each step's dt the stable one (CFL numbers) up to final_time; cfl_particles: a hybrid
    //  level's domain particles' share of a cell jump (0: off); the run stops when a finer level's
    //  stable dt is fine_level_substeps_max times smaller than its coarser level's, level 0's
    //  level0_dt_shrink_max times smaller than the first
    struct Adaptive
    {
        double cfl_wave             = 0;
        double cfl_diffusive        = 0;
        double cfl_particles        = 0.5;
        int fine_level_substeps_max = 1000;
        int level0_dt_shrink_max    = 1000;

        static auto fields(auto& self)
        {
            namespace dao = mkn::kul::dao;
            return std::tuple{dao::kv{"cfl_wave", self.cfl_wave, dao::required},
                              dao::kv{"cfl_diffusive", self.cfl_diffusive},
                              dao::kv{"cfl_particles", self.cfl_particles},
                              dao::kv{"fine_level_substeps_max", self.fine_level_substeps_max},
                              dao::kv{"level0_dt_shrink_max", self.level0_dt_shrink_max}};
        }
    };

    using Steps = damn::core::OneOf<Mode, Constant, Adaptive>;

    double start_time = 0;
    double final_time = 0;
    Steps steps       = Steps::of<Mode::constant>();

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"start_time", self.start_time},
                          dao::kv{"final_time", self.final_time, dao::required},
                          dao::kv{"steps", self.steps}};
    }
};

// what constant_steps takes: two of final_time, time_step and time_step_nbr (all three if they
//  agree)
struct ConstantSteps
{
    double start_time = 0;
    std::optional<double> final_time{};
    std::optional<double> time_step{};
    std::optional<int> time_step_nbr{};
};

// a constant stepper, its third value derived (final_time with a time_step: the nearest whole
//  step count, final_time moved onto the step grid if off it), checked
TimeStepper constant_steps(ConstantSteps const& in);

// t refused unless whole: finite times, final_time >= start_time; constant, a step > 0 whose
//  count spans the run (to its rounding: steps too short to move start_time kept; 0 for an empty
//  run only); adaptive, cfl_wave > 0, the others >= 0, the
//  stop ratios >= 1
void check(TimeStepper const& t);

} // namespace plamn::input


namespace plamn::input::detail
{

// steps of span from start to end: to 1e-9 of the longer of the two, and the rounding of the
//  times themselves; never if either is past a double
inline bool spans(double const start, double const end, double const span)
{
    double const total = end - start;
    if (!std::isfinite(total) or !std::isfinite(span))
        return false;
    double const rounding
        = 4 * std::numeric_limits<double>::epsilon() * std::max(std::abs(start), std::abs(end));
    return std::abs(total - span) <= 1e-9 * std::max(std::abs(total), std::abs(span)) + rounding;
}

} // namespace plamn::input::detail


namespace plamn::input
{

inline void check(TimeStepper const& t)
{
    using detail::fail;
    if (!std::isfinite(t.start_time) or !std::isfinite(t.final_time))
        fail("time: start_time and final_time must be finite");
    if (t.final_time < t.start_time)
        fail("time: the simulation time cannot be negative");
    if (t.steps.mode == TimeStepper::Mode::constant)
    {
        auto const& c = t.steps.get<TimeStepper::Mode::constant>();
        if (!(std::isfinite(c.time_step) and c.time_step > 0))
            fail("time: time_step must be finite and > 0");
        if (c.time_step_nbr < 0)
            fail("time: time_step_nbr must be >= 0");
        if (c.time_step_nbr == 0 and t.final_time != t.start_time)
            fail("time: time_step_nbr 0 for an empty run only");
        if (c.time_step_nbr > 0
            and !detail::spans(t.start_time, t.final_time, c.time_step * c.time_step_nbr))
            fail("time: time_step * time_step_nbr is not final_time - start_time");
        return;
    }
    auto const& a = t.steps.get<TimeStepper::Mode::adaptive>();
    if (!(a.cfl_wave > 0))
        fail("time: adaptive steps need cfl_wave > 0");
    if (a.cfl_diffusive < 0 or a.cfl_particles < 0)
        fail("time: cfl numbers must be >= 0");
    if (a.fine_level_substeps_max < 1 or a.level0_dt_shrink_max < 1)
        fail("time: fine_level_substeps_max and level0_dt_shrink_max must be >= 1");
}

inline TimeStepper constant_steps(ConstantSteps const& in)
{
    using detail::fail;
    bool const dt = in.time_step.has_value(), n = in.time_step_nbr.has_value(),
               end = in.final_time.has_value();
    if (!(dt and n and end) and (dt + n + end) != 2)
        fail("time: two of time_step, time_step_nbr and final_time");
    if (dt and !(std::isfinite(*in.time_step) and *in.time_step > 0))
        fail("time: time_step must be finite and > 0");
    if (n and *in.time_step_nbr < 0)
        fail("time: time_step_nbr must be >= 0");
    if (!std::isfinite(in.start_time) or (end and !std::isfinite(*in.final_time)))
        fail("time: start_time and final_time must be finite");

    TimeStepper::Constant c{.time_step = dt ? *in.time_step : 1., .time_step_nbr = 0};
    TimeStepper t{.start_time = in.start_time};
    if (dt and n) // final_time derived unless given, the two given kept
    {
        c.time_step_nbr = *in.time_step_nbr;
        t.final_time    = end ? *in.final_time : in.start_time + c.time_step * c.time_step_nbr;
        if (!std::isfinite(t.final_time))
            fail("time: start_time + time_step * time_step_nbr past a double");
    }
    else
    {
        t.final_time       = *in.final_time;
        double const total = t.final_time - t.start_time;
        if (!std::isfinite(total))
            fail("time: final_time - start_time past a double");
        if (total < 0)
            fail("time: the simulation time cannot be negative");
        if (dt and total > 0)
        {
            double const steps = total / c.time_step;
            if (!(steps < mkn::kul::max_v<int>))
                fail("time: (final_time - start_time) / time_step past an int's steps");
            c.time_step_nbr = static_cast<int>(std::nearbyint(steps));
            if (!detail::spans(t.start_time, t.final_time, c.time_step_nbr * c.time_step))
            { // off the step grid: onto it
                t.final_time = t.start_time + c.time_step_nbr * c.time_step;
                if (!std::isfinite(t.final_time))
                    fail("time: final_time on the step grid past a double");
            }
        }
        else if (n)
        {
            if ((total == 0) != (*in.time_step_nbr == 0))
                fail("time: time_step_nbr 0 for an empty run only, and only 0");
            c.time_step_nbr = *in.time_step_nbr;
            if (total > 0)
                c.time_step = total / c.time_step_nbr;
        }
    }
    t.steps.set<TimeStepper::Mode::constant>(c);
    check(t);
    return t;
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_TIME_STEPPER_HPP */
