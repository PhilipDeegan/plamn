#ifndef PLAMN_TIMESTEPPER_STEPPING_HPP
#define PLAMN_TIMESTEPPER_STEPPING_HPP

// where the run is in time: level 0's steps (the Timestepper's), each level's substeps (the
//  split, SAMRAI's), what a restart restores of them: doc/timestepper/timestepper.md

// IWYU pragma: no_forward_declare plamn::hierarchy::Hierarchy

#include "plamn/hierarchy/hierarchy.hpp"

#include "plamn/timestepper/timestepper.hpp"

#include "damn/amr/time_refinement.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <optional>
#include <vector>

namespace plamn::timestepper
{
template<std::size_t dim>
struct Stepping
{
    Timestepper timestepper; // each step's dt, the time after it
    double dt         = 0;   // this step's
    double t          = 0;   // now
    double start      = 0;   // the job's start (a restart's time)
    double final_time = 0;
    int steps         = 0; // the run's, a restart's included
    int steps_taken   = 0; // by this job
    int step_count    = 0; // constant dt: the job's steps (time_step_nbr)

    std::vector<int> level_steps;              // per level > 0: its substeps in the coarser step
    std::vector<std::vector<double>> substeps; // per level: its substeps' dts in the last advance
    // per level its dt (constant: the table; adaptive: its last stable); adaptive: the run's
    //  first level 0 dt (the shrink limit)
    std::vector<double> level_dts;
    double first_level0_dt = -1;

    // the substeps' split (SAMRAI's), kept across steps; made at the first advance
    std::optional<damn::amr::TimeRefinement<dim>> split;
    // a restart's, until the first advance: the split's state, the timestepper's (resumed: same
    //  mode and dt; else afresh from the restart)
    std::optional<damn::amr::TimeRefinementState> restored_split;
    std::optional<State> restored_timestepper;
};

// the timestepper from the job's start: a restart's resumed if it was saved
template<std::size_t dim>
void start(Stepping<dim>& s);
// a start or a restart (its dt or mode may differ): the levels' dts and the split afresh
template<std::size_t dim>
void restart(Stepping<dim>& s, hierarchy::Hierarchy<dim>& h);
// the split, made at the first advance (a restart's continues as it was)
template<std::size_t dim>
damn::amr::TimeRefinement<dim>& split(Stepping<dim>& s, damn::amr::TimeRefinementOptions const& o);
// level ln's step of dt taken: its count, its dt in this advance
template<std::size_t dim>
void substep(Stepping<dim>& s, std::size_t ln, double dt);
// constant dt: level ln's dt of the table (dt / time_ratio^ln)
template<std::size_t dim>
MKN_KUL_FN_SIG_RET double table_dt(Stepping<dim>& s, std::size_t ln, int time_ratio,
                                   int max_levels);
// level 0's step done: the time after it, the counts
template<std::size_t dim>
void end_step(Stepping<dim>& s);



template<std::size_t dim>
void start(Stepping<dim>& s)
{
    if (s.restored_timestepper)
        s.timestepper.resume(*s.restored_timestepper, s.start);
    else
        s.timestepper.start_at(s.start);
    s.restored_timestepper.reset();
}

template<std::size_t dim>
void restart(Stepping<dim>& s, hierarchy::Hierarchy<dim>& h)
{
    for (auto& level : h.levels)
        level.substep_weight = 0;
    s.level_dts.clear();
    s.first_level0_dt = -1;
    s.split.reset();
}

template<std::size_t dim>
damn::amr::TimeRefinement<dim>& split(Stepping<dim>& s, damn::amr::TimeRefinementOptions const& o)
{
    if (!s.split)
    {
        s.split.emplace(o);
        if (s.restored_split)
        {
            s.split->restore(*s.restored_split);
            s.restored_split.reset();
        }
    }
    return *s.split;
}

template<std::size_t dim>
void substep(Stepping<dim>& s, std::size_t const ln, double const dt)
{
    s.substeps.resize(std::max(s.substeps.size(), ln + 1));
    s.substeps[ln].push_back(dt);
    s.level_steps.resize(std::max(s.level_steps.size(), ln + 1));
    ++s.level_steps[ln];
}

template<std::size_t dim>
double table_dt(Stepping<dim>& s, std::size_t const ln, int const time_ratio, int const max_levels)
{
    if (s.level_dts.empty())
    {
        s.level_dts.push_back(s.timestepper.dt());
        for (int l = 1; l < max_levels; ++l)
            s.level_dts.push_back(s.level_dts.back() / time_ratio);
    }
    return s.level_dts.at(ln);
}

template<std::size_t dim>
void end_step(Stepping<dim>& s)
{
    s.t = s.timestepper.end_step();
    ++s.steps;
    ++s.steps_taken;
}

} // namespace plamn::timestepper

#endif // PLAMN_TIMESTEPPER_STEPPING_HPP
