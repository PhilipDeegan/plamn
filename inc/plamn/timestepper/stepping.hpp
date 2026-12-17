#ifndef PLAMN_TIMESTEPPER_STEPPING_HPP
#define PLAMN_TIMESTEPPER_STEPPING_HPP

// where the run is in time: level 0's steps, each level's substeps, their dts; the
//  HierarchyStepper's, stepped by its Spec's functions: doc/timestepper/timestepper.md

#include <cstdint>
#include <vector>

namespace plamn::timestepper
{
struct Stepping
{
    double dt       = 0; // this step's
    double t        = 0; // now
    double start    = 0; // the job's start (a restart's time)
    int steps       = 0; // the run's, a restart's included
    int steps_taken = 0; // by this job

    // the clock the times are counted on (constant: start + n * dt, adaptive: a Kahan sum): a
    //  restart of the same mode and dt continues it
    double clock_start        = 0;
    std::uint64_t clock_steps = 0;
    double compensation       = 0; // Kahan: the low order bits the sum lost

    std::vector<int> level_steps;              // per level > 0: its substeps in the coarser step
    std::vector<std::vector<double>> substeps; // per level: its substeps' dts in the last advance
    // per level its dt (constant: the table; adaptive: its last stable); adaptive: the run's
    //  first level 0 dt (the shrink limit)
    std::vector<double> level_dts;
    double first_level0_dt = -1;
};

} // namespace plamn::timestepper

#endif // PLAMN_TIMESTEPPER_STEPPING_HPP
