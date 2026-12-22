#ifndef PLAMN_INPUT_DICT_TIME_STEPPER_HPP
#define PLAMN_INPUT_DICT_TIME_STEPPER_HPP

#include "plamn/input/dict/reader.hpp"
#include "plamn/input/time_stepper.hpp"

#include <optional>
#include <string>

// the time stepper from simulation/start_time, final_time, time_step/, time_step_nbr
//  (input/dict/reader.hpp)
namespace plamn::input::dict
{

// time_step/mode: TimeStepper::Mode's value, constant when missing
inline TimeStepper time_stepper(Reader& r)
{
    using Mode            = TimeStepper::Mode;
    std::string const ts  = simulation + "time_step/";
    auto const start_time = r.maybe<double>(simulation + "start_time").value_or(0.);
    if (static_cast<Mode>(r.maybe<int>(ts + "mode").value_or(0)) == Mode::adaptive)
    {
        TimeStepper t{.start_time = start_time,
                      .final_time = r.need<double>(simulation + "final_time")};
        TimeStepper::Adaptive a;
        a.cfl_wave      = r.need<double>(ts + "cfl_wave");
        a.cfl_diffusive = r.maybe<double>(ts + "cfl_diffusive").value_or(a.cfl_diffusive);
        a.cfl_particles = r.maybe<double>(ts + "cfl_particles").value_or(a.cfl_particles);
        a.fine_level_substeps_max
            = r.maybe<int>(ts + "fine_level_substeps_max").value_or(a.fine_level_substeps_max);
        a.level0_dt_shrink_max
            = r.maybe<int>(ts + "level0_dt_shrink_max").value_or(a.level0_dt_shrink_max);
        t.steps.set<Mode::adaptive>(a);
        check(t);
        return t;
    }
    return constant_steps({.start_time    = start_time,
                           .final_time    = r.maybe<double>(simulation + "final_time"),
                           .time_step     = r.maybe<double>(ts + "value"),
                           .time_step_nbr = r.maybe<int>(simulation + "time_step_nbr")});
}

} // namespace plamn::input::dict

#endif /* PLAMN_INPUT_DICT_TIME_STEPPER_HPP */
