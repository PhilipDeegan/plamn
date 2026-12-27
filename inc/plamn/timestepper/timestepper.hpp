#ifndef PLAMN_TIMESTEPPER_TIMESTEPPER_HPP
#define PLAMN_TIMESTEPPER_TIMESTEPPER_HPP

// the input's time steps as damn's (damn::amr::Stepper, doc/amr/stepper.md in damn) and the
//  levels' CFL numbers: doc/timestepper/timestepper.md

#include "plamn/input/time_stepper.hpp"

#include "damn/amr/stepper.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

namespace plamn::timestepper
{
struct CFL
{
    double wave      = 0;
    double diffusive = 0;
    double particles = 0.5; // a hybrid level's domain particles: this share of a cell jump
};

// input checked (input::check)
MKN_KUL_FN_SIG_RET damn::amr::StepSpec spec_from(input::TimeStepper const& input);
MKN_KUL_FN_SIG_RET CFL cfl_from(input::TimeStepper const& input);
} // namespace plamn::timestepper


namespace plamn::timestepper
{
inline damn::amr::StepSpec spec_from(input::TimeStepper const& input)
{
    using Mode = input::TimeStepper::Mode;
    input::check(input);
    auto spec = [&] {
        if (input.steps.mode == Mode::constant)
        {
            auto const& c = input.steps.get<Mode::constant>();
            return damn::amr::constant_steps(c.time_step, c.time_step_nbr);
        }
        auto const& a = input.steps.get<Mode::adaptive>();
        return damn::amr::adaptive_steps(input.final_time, a.fine_level_substeps_max,
                                         a.level0_dt_shrink_max);
    }();
    spec.final_time = input.final_time;
    return spec;
}

inline CFL cfl_from(input::TimeStepper const& input)
{
    using Mode = input::TimeStepper::Mode;
    if (input.steps.mode != Mode::adaptive)
        return {};
    auto const& a = input.steps.get<Mode::adaptive>();
    return {a.cfl_wave, a.cfl_diffusive, a.cfl_particles};
}
} // namespace plamn::timestepper

#endif // PLAMN_TIMESTEPPER_TIMESTEPPER_HPP
