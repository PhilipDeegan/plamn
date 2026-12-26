#ifndef PLAMN_SIMULATOR_HIERARCHY_STEPPER_HPP
#define PLAMN_SIMULATOR_HIERARCHY_STEPPER_HPP

// HierarchyStepper: a hierarchy's stepping, the levels' work the ops' (the Simulator's). It owns
//  where the run is in time (timestepper::Stepping), the substeps' split over the levels
//  (damn::amr::TimeRefinement) and what a restart restores of them; the input's Spec steps them,
//  its mode's functions chosen once. doc/simulator/hierarchy_stepper.md
//
// ops:
//   bound(ln, cfl) -> double    level ln's stable dt bound over the ranks (not above 0: a
//                               non-finite wave speed)
//   advance(ln, step), prepare_step(ln, t), first_step(ln, t, coarse_t, coarse_dt),
//   last_step(ln), synchronize(ln, t), after_step(ln, t, last): a level's step and its
//                               boundaries (damn::amr::TimeRefinement's hooks)

#include "plamn/timestepper/stepping.hpp"
#include "plamn/timestepper/timestepper.hpp"

#include "damn/amr/hierarchy.hpp"
#include "damn/amr/time_refinement.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace plamn
{
template<std::size_t dim>
class HierarchyStepper
{
public:
    using Spec     = timestepper::Spec;
    using Stepping = timestepper::Stepping;

    // a restart's: where it was, its clock and split (none: afresh)
    struct Restored
    {
        double time = 0;
        int steps   = 0;
        std::optional<timestepper::State> clock{};
        std::optional<damn::amr::TimeRefinementState> split{};
    };

    void set(Spec const& spec)
    {
        spec_        = spec;
        stepping_    = Stepping{};
        stepping_.dt = spec.dt;
    }
    MKN_KUL_FN_SIG_RET Spec const& spec() const { return spec_; }
    MKN_KUL_FN_SIG_RET Stepping const& time() const { return stepping_; }
    MKN_KUL_FN_SIG_RET bool finished() const { return spec_.finished(spec_, stepping_); }

    // from the start (a restart's time): the levels' dts and the split afresh, the clock
    //  continued if restored and the Spec resumes it, the first step's dt (time().dt)
    void start(auto& ops);
    // the next level 0 step, the split made with split on the first; its dt
    MKN_KUL_FN_SIG_RET double advance(damn::amr::Hierarchy<dim> const& boxes, auto& ops,
                                      damn::amr::TimeRefinementOptions const& split);

    // what a restart keeps of the clock and the split
    MKN_KUL_FN_SIG_RET timestepper::State clock_state() const;
    MKN_KUL_FN_SIG_RET std::optional<damn::amr::TimeRefinementState> split_state() const
    {
        return split_ ? std::optional{split_->state()} : std::nullopt;
    }
    // a restart's: its time the start, its clock applied at start(), its split at the split's
    //  making
    void restore(Restored const& r);

private:
    template<typename Ops>
    struct Hooks; // damn::amr::TimeRefinement's, ops' with the stepper's dts and counts

    // the Spec's Stable over hooks (alive across the call it is passed to)
    template<typename Ops>
    MKN_KUL_FN_SIG_RET static timestepper::Stable stable_(Hooks<Ops>& hooks);
    MKN_KUL_FN_SIG_RET double stable_dt_(std::size_t ln, double t, auto& ops);

    Spec spec_{};
    Stepping stepping_{};
    std::optional<damn::amr::TimeRefinement<dim>> split_;
    std::optional<timestepper::State> restored_clock_;
    std::optional<damn::amr::TimeRefinementState> restored_split_;
    int max_levels_ = 1;             // the hierarchy's
    std::vector<int> time_ratios_{}; // the split's, per level (level 0's unread)
};

template<std::size_t dim>
template<typename Ops>
struct HierarchyStepper<dim>::Hooks
{
    HierarchyStepper& self;
    Ops& ops;

    void advance(int const ln, damn::amr::Step const& step)
    {
        auto const l = static_cast<std::size_t>(ln);
        auto& s      = self.stepping_;
        s.substeps.resize(std::max(s.substeps.size(), l + 1));
        s.substeps[l].push_back(step.dt);
        s.level_steps.resize(std::max(s.level_steps.size(), l + 1));
        ++s.level_steps[l];
        ops.advance(ln, step);
    }
    // the dt level ln asks for after a step (the split is on it)
    double next_dt(int const ln, damn::amr::Step const& step)
    {
        return self.spec_.level_dt(
            self.spec_, self.stepping_,
            {static_cast<std::size_t>(ln), step, self.max_levels_, self.time_ratios_},
            stable_(*this));
    }
    void prepare_step(int const ln, double const t) { ops.prepare_step(ln, t); }
    void first_step(int const ln, double const t, double const ct, double const cdt)
    {
        auto const l = static_cast<std::size_t>(ln);
        auto& s      = self.stepping_;
        s.level_steps.resize(std::max(s.level_steps.size(), l + 1));
        s.level_steps[l] = 0; // SAMRAI counts a level's steps within the coarser level's step
        ops.first_step(ln, t, ct, cdt);
    }
    void last_step(int const ln) { ops.last_step(ln); }
    void synchronize(int const ln, double const t) { ops.synchronize(ln, t); }
    void after_step(int const ln, double const t, bool const last) { ops.after_step(ln, t, last); }
};

template<std::size_t dim>
void HierarchyStepper<dim>::start(auto& ops)
{
    auto& s = stepping_;
    s.level_dts.clear();
    s.first_level0_dt = -1;
    split_.reset();
    s.t = s.start;
    if (restored_clock_ and spec_.resumes(spec_, *restored_clock_))
    {
        s.clock_start  = restored_clock_->start;
        s.clock_steps  = restored_clock_->steps;
        s.compensation = restored_clock_->compensation;
    }
    else
    {
        s.clock_start  = s.t;
        s.clock_steps  = 0;
        s.compensation = 0;
    }
    restored_clock_.reset();
    Hooks<std::remove_reference_t<decltype(ops)>> hooks{*this, ops};
    s.dt = spec_.next_dt(spec_, s, stable_(hooks));
}

template<std::size_t dim>
double HierarchyStepper<dim>::advance(damn::amr::Hierarchy<dim> const& boxes, auto& ops,
                                      damn::amr::TimeRefinementOptions const& split)
{
    auto& s     = stepping_;
    max_levels_ = boxes.max_levels;
    time_ratios_.assign(static_cast<std::size_t>(std::max(max_levels_, 1)), split.time_ratio);
    for (std::size_t l = 0; l < std::min(time_ratios_.size(), split.time_ratios.size()); ++l)
        if (split.time_ratios[l] > 0)
            time_ratios_[l] = split.time_ratios[l];
    Hooks<std::remove_reference_t<decltype(ops)>> hooks{*this, ops};
    s.dt = spec_.next_dt(spec_, s, stable_(hooks));
    if (!(s.dt > 0))
    {
        std::ostringstream ss;
        ss << std::setprecision(17) << "plamn: zero-length step on level 0 at t = " << s.t;
        throw std::runtime_error(ss.str());
    }
    if (!split_) // the substeps' split
    {
        split_.emplace(split);
        if (restored_split_) // a restart: the split continues as it was
            split_->restore(*restored_split_);
        restored_split_.reset();
    }
    s.substeps.clear();
    split_->advance(boxes, hooks, s.t, s.dt);
    spec_.end_step(s);
    ++s.steps;
    ++s.steps_taken;
    return s.dt;
}

template<std::size_t dim>
timestepper::State HierarchyStepper<dim>::clock_state() const
{
    return {.mode         = static_cast<int>(spec_.mode),
            .dt           = stepping_.dt,
            .start        = stepping_.clock_start,
            .steps        = stepping_.clock_steps,
            .compensation = stepping_.compensation};
}

template<std::size_t dim>
void HierarchyStepper<dim>::restore(Restored const& r)
{
    stepping_.start = r.time;
    stepping_.t     = r.time;
    stepping_.steps = r.steps;
    restored_clock_ = r.clock;
    restored_split_ = r.split;
}

template<std::size_t dim>
template<typename Ops>
timestepper::Stable HierarchyStepper<dim>::stable_(Hooks<Ops>& hooks)
{
    return {&hooks, [](void* p, std::size_t const ln, double const t) {
                auto& h = *static_cast<Hooks<Ops>*>(p);
                return h.self.stable_dt_(ln, t, h.ops);
            }};
}

// a level's stable dt over the ranks, with the adaptive run stops: a non-finite wave speed, level
//  0's dt more than level0_dt_shrink_max times under the run's first one, a finer level's more
//  than fine_level_substeps_max times under its coarser level's last
template<std::size_t dim>
double HierarchyStepper<dim>::stable_dt_(std::size_t const ln, double const t, auto& ops)
{
    auto& s       = stepping_;
    auto const dt = ops.bound(ln, spec_.cfl);
    auto const at = [&] {
        std::ostringstream ss;
        ss << std::setprecision(17) << " on level " << ln << " at t = " << t;
        return ss.str();
    };
    if (!(dt > 0)) // every rank: the first such cell logged by the rank that has it
        throw std::runtime_error("plamn: non-finite wave speed" + at());
    if (s.level_dts.size() <= ln)
        s.level_dts.resize(ln + 1, -1);
    if (ln == 0)
    {
        if (s.first_level0_dt < 0)
            s.first_level0_dt = dt;
        else if (!(s.first_level0_dt <= spec_.level0_dt_shrink_max * dt))
        {
            std::ostringstream ss;
            ss << std::setprecision(17) << "plamn: stable dt" << at() << " is " << dt
               << ", more than level0_dt_shrink_max = " << spec_.level0_dt_shrink_max
               << " times smaller than the run's first (" << s.first_level0_dt << ")";
            throw std::runtime_error(ss.str());
        }
    }
    else if (auto const coarser = s.level_dts[ln - 1];
             !(coarser <= spec_.fine_level_substeps_max * dt))
    {
        std::ostringstream ss;
        ss << std::setprecision(17) << "plamn: stable dt" << at() << " is " << dt
           << ", more than fine_level_substeps_max = " << spec_.fine_level_substeps_max
           << " times smaller than on level " << ln - 1 << " (" << coarser << ")";
        throw std::runtime_error(ss.str());
    }
    return s.level_dts[ln] = dt;
}

} // namespace plamn

#endif /*PLAMN_SIMULATOR_HIERARCHY_STEPPER_HPP*/
