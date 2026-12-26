#ifndef PLAMN_TIMESTEPPER_TIMESTEPPER_HPP
#define PLAMN_TIMESTEPPER_TIMESTEPPER_HPP

// the simulation's time steps, constant or adaptive, from simulation/time_step: the Spec, its
//  mode's functions chosen once: doc/timestepper/timestepper.md
// times counted from the clock's start (constant: start + n * dt, adaptive: a Kahan sum) so a
//  restart of the same mode and dt resumes the times bit for bit

#include "plamn/input/time_stepper.hpp"
#include "plamn/timestepper/stepping.hpp"

#include "damn/amr/time_refinement.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace plamn::timestepper
{
// simulation/time_step's CFL numbers
struct CFL
{
    double wave      = 0;
    double diffusive = 0;
    double particles = 0.5; // a hybrid level's domain particles: this share of a cell jump
};

// what a restart keeps of the clock: the mode and dt it was for, its start, steps, Kahan
//  compensation
struct State
{
    int mode            = 0;
    double dt           = 0;
    double start        = 0;
    std::uint64_t steps = 0;
    double compensation = 0;
};

// a level's stable dt over the ranks at t, the adaptive run's stops checked (the stepper's): only
//  adaptive asks
struct Stable
{
    void* self;
    double (*fn)(void* self, std::size_t ln, double t);

    double operator()(std::size_t const ln, double const t) const { return fn(self, ln, t); }
};

// level ln's next dt after step (damn::amr::TimeRefinement's), on a hierarchy of max_levels
//  levels; time_ratios: each level's substeps in its coarser level's step (level 0's unread)
struct LevelStep
{
    std::size_t ln;
    damn::amr::Step const& step;
    int max_levels;
    std::vector<int> const& time_ratios;
};

using Mode = input::TimeStepper::Mode;

struct Spec;
} // namespace plamn::timestepper


namespace plamn::timestepper::constant
{
double next_dt(Spec const& spec, Stepping const& s, Stable const& stable);
double level_dt(Spec const& spec, Stepping& s, LevelStep const& at, Stable const& stable);
double end_step(Stepping& s);
bool finished(Spec const& spec, Stepping const& s);
bool resumes(Spec const& spec, State const& saved);
} // namespace plamn::timestepper::constant


namespace plamn::timestepper::adaptive
{
double next_dt(Spec const& spec, Stepping const& s, Stable const& stable);
double level_dt(Spec const& spec, Stepping& s, LevelStep const& at, Stable const& stable);
double end_step(Stepping& s);
bool finished(Spec const& spec, Stepping const& s);
bool resumes(Spec const& spec, State const& saved);
} // namespace plamn::timestepper::adaptive


namespace plamn::timestepper
{
// the input's steps: constant, dt each; adaptive, each level's stable dt up to final_time
struct Spec
{
    Mode mode         = Mode::constant;
    double dt         = 0; // constant: every level 0 step's
    double final_time = 0;
    int step_count    = 0; // constant: the job's steps (time_step_nbr)
    CFL cfl           = {};
    // adaptive run stops: a finer level's stable dt more than this many times smaller than its
    //  coarser level's; level 0's more than that many times smaller than the run's first
    int fine_level_substeps_max = 1000;
    int level0_dt_shrink_max    = 1000;

    // the mode's, chosen once (FROM):
    //  level 0's next dt (adaptive: stable, up to final_time)
    double (*next_dt)(Spec const&, Stepping const&, Stable const&) = constant::next_dt;
    //  a level's next dt (constant: dt over the time ratios down to ln; adaptive: level 0 its
    //  step's, a finer
    //   level its stable dt, at most its coarser level's step)
    double (*level_dt)(Spec const&, Stepping&, LevelStep const&, Stable const&)
        = constant::level_dt;
    //  a step of s.dt done: the time after it
    double (*end_step)(Stepping&) = constant::end_step;
    //  the job done (constant: its step count; adaptive: final_time reached)
    bool (*finished)(Spec const&, Stepping const&) = constant::finished;
    //  a restart's clock continued (same mode; constant: and dt), else started afresh
    bool (*resumes)(Spec const&, State const&) = constant::resumes;

    // input checked (input::check)
    MKN_KUL_FN_SIG_RET static Spec FROM(input::TimeStepper const& input);
};



inline Spec Spec::FROM(input::TimeStepper const& input)
{
    input::check(input);
    auto const& t = input;
    Spec s;
    s.mode       = t.steps.mode;
    s.final_time = t.final_time;
    if (s.mode == Mode::constant)
    {
        auto const& c = t.steps.get<Mode::constant>();
        s.dt          = c.time_step;
        s.step_count  = c.time_step_nbr;
    }
    else
    {
        auto const& a             = t.steps.get<Mode::adaptive>();
        s.cfl                     = {a.cfl_wave, a.cfl_diffusive, a.cfl_particles};
        s.fine_level_substeps_max = a.fine_level_substeps_max;
        s.level0_dt_shrink_max    = a.level0_dt_shrink_max;
        s.next_dt                 = adaptive::next_dt;
        s.level_dt                = adaptive::level_dt;
        s.end_step                = adaptive::end_step;
        s.finished                = adaptive::finished;
        s.resumes                 = adaptive::resumes;
    }
    return s;
}

inline double constant::next_dt(Spec const& spec, Stepping const&, Stable const&)
{
    return spec.dt;
}

inline double constant::level_dt(Spec const& spec, Stepping& s, LevelStep const& at, Stable const&)
{
    if (s.level_dts.empty()) // the table: the coarser level's dt over the level's time ratio
    {
        s.level_dts.push_back(spec.dt);
        for (int l = 1; l < at.max_levels; ++l)
            s.level_dts.push_back(s.level_dts.back()
                                  / at.time_ratios.at(static_cast<std::size_t>(l)));
    }
    return s.level_dts.at(at.ln);
}

inline double constant::end_step(Stepping& s)
{
    return s.t = s.clock_start + static_cast<double>(++s.clock_steps) * s.dt;
}

inline bool constant::finished(Spec const& spec, Stepping const& s)
{
    return s.steps_taken >= spec.step_count;
}

inline bool constant::resumes(Spec const& spec, State const& saved)
{
    return saved.mode == static_cast<int>(Mode::constant) and saved.dt == spec.dt;
}

inline double adaptive::next_dt(Spec const& spec, Stepping const& s, Stable const& stable)
{
    return std::min(stable(0, s.t), spec.final_time - s.t);
}

inline double adaptive::level_dt(Spec const&, Stepping&, LevelStep const& at, Stable const& stable)
{
    if (at.ln == 0)
        return at.step.dt;
    return std::min(at.step.coarse_dt, stable(at.ln, at.step.t + at.step.dt));
}

inline double adaptive::end_step(Stepping& s)
{
    ++s.clock_steps;
    double const y    = s.dt - s.compensation;
    double const next = s.t + y;
    s.compensation    = (next - s.t) - y;
    return s.t        = next;
}

inline bool adaptive::finished(Spec const& spec, Stepping const& s)
{
    return !(s.t < spec.final_time);
}

inline bool adaptive::resumes(Spec const&, State const& saved)
{
    return saved.mode == static_cast<int>(Mode::adaptive);
}
} // namespace plamn::timestepper

#endif // PLAMN_TIMESTEPPER_TIMESTEPPER_HPP
