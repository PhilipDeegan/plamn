#ifndef PLAMN_TIMESTEPPER_TIMESTEPPER_HPP
#define PLAMN_TIMESTEPPER_TIMESTEPPER_HPP

// the simulation's time steps, constant or adaptive, from simulation/time_step: the Spec, its
//  mode's functions chosen once: doc/timestepper/timestepper.md
// times counted from the clock's start (constant: start + n * dt, adaptive: a Kahan sum) so a
//  restart of the same mode and dt resumes the times bit for bit

#include "plamn/initializer/data_provider.hpp"

#include "plamn/timestepper/stepping.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "damn/amr/time_refinement.hpp"

#include "dict.hpp"
#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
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
//  levels and time_ratio
struct LevelStep
{
    std::size_t ln;
    damn::amr::Step const& step;
    int max_levels;
    int time_ratio;
};

struct Spec;

namespace constant
{
    double next_dt(Spec const& spec, Stepping const& s, Stable const& stable);
    double level_dt(Spec const& spec, Stepping& s, LevelStep const& at, Stable const& stable);
    double end_step(Stepping& s);
    bool finished(Spec const& spec, Stepping const& s);
    bool resumes(Spec const& spec, State const& saved);
} // namespace constant

namespace adaptive
{
    double next_dt(Spec const& spec, Stepping const& s, Stable const& stable);
    double level_dt(Spec const& spec, Stepping& s, LevelStep const& at, Stable const& stable);
    double end_step(Stepping& s);
    bool finished(Spec const& spec, Stepping const& s);
    bool resumes(Spec const& spec, State const& saved);
} // namespace adaptive

// the input's steps: constant, dt each; adaptive, each level's stable dt up to final_time
struct Spec
{
    TimeStepType mode = TimeStepType::constant;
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
    //  a level's next dt (constant: dt / time_ratio^ln; adaptive: level 0 its step's, a finer
    //   level its stable dt, at most its coarser level's step)
    double (*level_dt)(Spec const&, Stepping&, LevelStep const&, Stable const&)
        = constant::level_dt;
    //  a step of s.dt done: the time after it
    double (*end_step)(Stepping&) = constant::end_step;
    //  the job done (constant: its step count; adaptive: final_time reached)
    bool (*finished)(Spec const&, Stepping const&) = constant::finished;
    //  a restart's clock continued (same mode; constant: and dt), else started afresh
    bool (*resumes)(Spec const&, State const&) = constant::resumes;

    // dict: the whole dict (its "simulation" node)
    MKN_KUL_FN_SIG_RET static Spec FROM(initializer::Dict const& dict);
};



inline Spec Spec::FROM(initializer::Dict const& dict)
{
    Spec s;
    s.mode          = cppdict::get_value(dict, "simulation/time_step/mode", TimeStepType::constant);
    s.dt            = cppdict::get_value(dict, "simulation/time_step/value", 0.);
    s.final_time    = dict["simulation"]["final_time"].template to<double>();
    s.step_count    = cppdict::get_value(dict, "simulation/time_step_nbr", 0);
    s.cfl.wave      = cppdict::get_value(dict, "simulation/time_step/cfl_wave", 0.);
    s.cfl.diffusive = cppdict::get_value(dict, "simulation/time_step/cfl_diffusive", 0.);
    s.cfl.particles = cppdict::get_value(dict, "simulation/time_step/cfl_particles", 0.5);
    s.fine_level_substeps_max
        = cppdict::get_value(dict, "simulation/time_step/fine_level_substeps_max", 1000);
    s.level0_dt_shrink_max
        = cppdict::get_value(dict, "simulation/time_step/level0_dt_shrink_max", 1000);
    if (s.mode == TimeStepType::adaptive)
    {
        if (s.cfl.wave <= 0)
            throw std::runtime_error("plamn timestepper: adaptive needs cfl_wave > 0");
        s.next_dt  = adaptive::next_dt;
        s.level_dt = adaptive::level_dt;
        s.end_step = adaptive::end_step;
        s.finished = adaptive::finished;
        s.resumes  = adaptive::resumes;
    }
    return s;
}

inline double constant::next_dt(Spec const& spec, Stepping const&, Stable const&)
{
    return spec.dt;
}

inline double constant::level_dt(Spec const& spec, Stepping& s, LevelStep const& at, Stable const&)
{
    if (s.level_dts.empty()) // the table: dt / time_ratio per level
    {
        s.level_dts.push_back(spec.dt);
        for (int l = 1; l < at.max_levels; ++l)
            s.level_dts.push_back(s.level_dts.back() / at.time_ratio);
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
    return saved.mode == static_cast<int>(TimeStepType::constant) and saved.dt == spec.dt;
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
    return saved.mode == static_cast<int>(TimeStepType::adaptive);
}

} // namespace plamn::timestepper

#endif // PLAMN_TIMESTEPPER_TIMESTEPPER_HPP
