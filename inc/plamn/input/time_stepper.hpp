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

    // steps of one dt: two of time_step, time_step_nbr and final_time (all three if they agree:
    //  as resolved)
    struct Constant
    {
        std::optional<double> time_step{};
        std::optional<int> time_step_nbr{};

        static auto fields(auto& self)
        {
            namespace dao = mkn::kul::dao;
            return std::tuple{dao::kv{"time_step", self.time_step},
                              dao::kv{"time_step_nbr", self.time_step_nbr}};
        }
    };

    // each step's dt the stable one (CFL numbers) up to final_time, which is required;
    //  cfl_particles: a hybrid level's domain particles' share of a cell jump (0: off); the run
    //  stops when a finer level's stable dt is fine_level_substeps_max times smaller than its
    //  coarser level's, level 0's level0_dt_shrink_max times smaller than the first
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
    std::optional<double> final_time{};
    Steps steps = Steps::of<Mode::constant>();

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"start_time", self.start_time},
                          dao::kv{"final_time", self.final_time}, dao::kv{"steps", self.steps}};
    }
};

// t with what is derived set and checked: constant, the third of time_step, time_step_nbr and
//  final_time (a final_time with a time_step: the nearest whole step count, final_time kept if on
//  the step grid); adaptive, final_time required
TimeStepper resolved(TimeStepper t);

} // namespace plamn::input


namespace plamn::input::detail
{

inline TimeStepper resolved_constant(TimeStepper t)
{
    auto& c       = t.steps.get<TimeStepper::Mode::constant>();
    bool const dt = c.time_step.has_value(), n = c.time_step_nbr.has_value(),
               end = t.final_time.has_value();
    if (dt and !(std::isfinite(*c.time_step) and *c.time_step > 0))
        fail("time: time_step must be finite and > 0");
    if (n and *c.time_step_nbr < 0)
        fail("time: time_step_nbr must be >= 0");
    if (!std::isfinite(t.start_time) or (end and !std::isfinite(*t.final_time)))
        fail("time: start_time and final_time must be finite");
    if (dt and n and end)
    {
        double const span = *c.time_step * *c.time_step_nbr;
        if (std::abs(t.start_time + span - *t.final_time)
            > 1e-9 * std::max(1., std::abs(*t.final_time)))
            fail("time: time_step * time_step_nbr is not final_time - start_time");
        return t;
    }
    if ((dt + n + end) != 2)
        fail("time: two of time_step, time_step_nbr and final_time");
    if (dt and n) // final_time the derived one, the two given kept
    {
        t.final_time = t.start_time + *c.time_step * *c.time_step_nbr;
        return t;
    }
    double const total = *t.final_time - t.start_time;
    if (total < 0)
        fail("time: the simulation time cannot be negative");
    if (dt)
    {
        if (total == 0) // an empty run: no steps
        {
            c.time_step_nbr = 0;
            return t;
        }
        double const steps = total / *c.time_step;
        if (!(steps < mkn::kul::max_v<int>))
            fail("time: (final_time - start_time) / time_step past an int's steps");
        c.time_step_nbr = static_cast<int>(std::nearbyint(steps));
        if (std::abs(steps - *c.time_step_nbr) > 1e-6)
            t.final_time = t.start_time + *c.time_step_nbr * *c.time_step;
    }
    else
    {
        if ((total == 0) != (*c.time_step_nbr == 0))
            fail("time: time_step_nbr 0 for an empty run only, and only 0");
        c.time_step = total == 0 ? 1. : total / *c.time_step_nbr;
    }
    return t;
}

} // namespace plamn::input::detail


namespace plamn::input
{

inline TimeStepper resolved(TimeStepper t)
{
    if (t.steps.mode == TimeStepper::Mode::constant)
        return detail::resolved_constant(std::move(t));
    auto const& a = t.steps.get<TimeStepper::Mode::adaptive>();
    if (!t.final_time)
        detail::fail("time: adaptive steps need final_time");
    if (*t.final_time < t.start_time)
        detail::fail("time: the simulation time cannot be negative");
    if (!(a.cfl_wave > 0))
        detail::fail("time: adaptive steps need cfl_wave > 0");
    if (a.cfl_diffusive < 0 or a.cfl_particles < 0)
        detail::fail("time: cfl numbers must be >= 0");
    if (a.fine_level_substeps_max < 1 or a.level0_dt_shrink_max < 1)
        detail::fail("time: fine_level_substeps_max and level0_dt_shrink_max must be >= 1");
    return t;
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_TIME_STEPPER_HPP */
