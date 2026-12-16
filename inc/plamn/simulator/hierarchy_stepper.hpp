#ifndef PLAMN_SIMULATOR_HIERARCHY_STEPPER_HPP
#define PLAMN_SIMULATOR_HIERARCHY_STEPPER_HPP

// HierarchyStepper: a hierarchy's stepping, the levels' work the ops' (the Simulator's): level
//  0's dt (Timestepper), the substeps' split over the levels (damn::amr::TimeRefinement), each
//  level's dt with the adaptive run's stops, the last step's substep dts, and what a restart keeps
//  of them. doc/simulator/hierarchy_stepper.md
//
// ops:
//   bound(ln, cfl) -> double    level ln's stable dt bound over the ranks (not above 0: a
//                               non-finite wave speed)
//   advance(ln, step), prepare_step(ln, t), first_step(ln, t, coarse_t, coarse_dt),
//   last_step(ln), synchronize(ln, t), after_step(ln, t, last): a level's step and its
//                               boundaries (damn::amr::TimeRefinement's hooks)

#include "plamn/simulator/timestepper.hpp"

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
    // what a restart keeps (none: started afresh)
    struct State
    {
        std::optional<Timestepper::State> timestepper{};
        std::optional<damn::amr::TimeRefinementState> split{};
    };
    // a coarse step: its dt, the time after it
    struct Stepped
    {
        double dt, t;
    };

    void set(Timestepper const& timestepper) { timestepper_ = timestepper; }
    MKN_KUL_FN_SIG_RET Timestepper const& timestepper() const { return timestepper_; }

    // from t (a start or a restart: its dt or mode may differ): the levels' dts and the split
    //  afresh, the timestepper resumed if restored; the first step's dt
    MKN_KUL_FN_SIG_RET double start(double t, auto& ops);
    // the next coarse step from t, the split made with split on the first
    MKN_KUL_FN_SIG_RET Stepped advance(damn::amr::Hierarchy<dim> const& boxes, auto& ops, double t,
                                       damn::amr::TimeRefinementOptions const& split);

    MKN_KUL_FN_SIG_RET State state() const;
    // applied at the next start (the timestepper) and the split's making
    void restore(State const& state) { restored_ = state; }

    // level ln's substeps' dts in the last advance
    MKN_KUL_FN_SIG_RET std::vector<double> substep_dts(std::size_t const ln) const
    {
        return ln < substep_dts_.size() ? substep_dts_[ln] : std::vector<double>{};
    }

private:
    template<typename Ops>
    struct Hooks; // damn::amr::TimeRefinement's, ops' with the stepper's dts

    MKN_KUL_FN_SIG_RET double stable_dt_(std::size_t ln, double t, auto& ops);
    MKN_KUL_FN_SIG_RET double next_dt_(std::size_t ln, damn::amr::Step const& step, auto& ops);

    Timestepper timestepper_;
    std::optional<damn::amr::TimeRefinement<dim>> split_;
    State restored_{};
    std::vector<double> level_dts_;                // adaptive: each level's last, else the table
    double first_level0_dt_ = -1;                  // adaptive: the run's first (shrink limit)
    std::vector<std::vector<double>> substep_dts_; // per level, in the last advance
    int max_levels_ = 1, time_ratio_ = 1;          // the hierarchy's, the split's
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
        self.substep_dts_.resize(std::max(self.substep_dts_.size(), l + 1));
        self.substep_dts_[l].push_back(step.dt);
        ops.advance(ln, step);
    }
    // the dt level ln asks for after a step (the split is on it)
    double next_dt(int const ln, damn::amr::Step const& step)
    {
        return self.next_dt_(static_cast<std::size_t>(ln), step, ops);
    }
    void prepare_step(int const ln, double const t) { ops.prepare_step(ln, t); }
    void first_step(int const ln, double const t, double const ct, double const cdt)
    {
        ops.first_step(ln, t, ct, cdt);
    }
    void last_step(int const ln) { ops.last_step(ln); }
    void synchronize(int const ln, double const t) { ops.synchronize(ln, t); }
    void after_step(int const ln, double const t, bool const last) { ops.after_step(ln, t, last); }
};

template<std::size_t dim>
double HierarchyStepper<dim>::start(double const t, auto& ops)
{
    level_dts_.clear();
    first_level0_dt_ = -1;
    split_.reset();
    if (restored_.timestepper)
        timestepper_.resume(*restored_.timestepper, t);
    else
        timestepper_.start_at(t);
    restored_.timestepper.reset();
    return timestepper_.next([&](auto const&) { return stable_dt_(0, t, ops); });
}

template<std::size_t dim>
auto HierarchyStepper<dim>::advance(damn::amr::Hierarchy<dim> const& boxes, auto& ops,
                                    double const t, damn::amr::TimeRefinementOptions const& split)
    -> Stepped
{
    max_levels_   = boxes.max_levels;
    time_ratio_   = split.time_ratio;
    auto const dt = timestepper_.next([&](auto const&) { return stable_dt_(0, t, ops); });
    if (!(dt > 0))
    {
        std::ostringstream ss;
        ss << std::setprecision(17) << "plamn: zero-length step on level 0 at t = " << t;
        throw std::runtime_error(ss.str());
    }
    if (!split_) // the substeps' split
    {
        split_.emplace(split);
        if (restored_.split) // a restart: the split continues as it was
            split_->restore(*restored_.split);
        restored_.split.reset();
    }
    substep_dts_.clear();
    Hooks<std::remove_reference_t<decltype(ops)>> hooks{*this, ops};
    split_->advance(boxes, hooks, t, dt);
    return {dt, timestepper_.end_step()};
}

template<std::size_t dim>
auto HierarchyStepper<dim>::state() const -> State
{
    return {.timestepper = timestepper_.state(),
            .split       = split_ ? std::optional{split_->state()} : std::nullopt};
}

// a level's stable dt over the ranks, with the adaptive run stops: a non-finite wave speed, level
//  0's dt more than level0_dt_shrink_max times under the run's first one, a finer level's more
//  than fine_level_substeps_max times under its coarser level's last
template<std::size_t dim>
double HierarchyStepper<dim>::stable_dt_(std::size_t const ln, double const t, auto& ops)
{
    auto const dt = ops.bound(ln, timestepper_.cfl());
    auto const at = [&] {
        std::ostringstream ss;
        ss << std::setprecision(17) << " on level " << ln << " at t = " << t;
        return ss.str();
    };
    if (!(dt > 0)) // every rank: the first such cell logged by the rank that has it
        throw std::runtime_error("plamn: non-finite wave speed" + at());
    if (level_dts_.size() <= ln)
        level_dts_.resize(ln + 1, -1);
    if (ln == 0)
    {
        if (first_level0_dt_ < 0)
            first_level0_dt_ = dt;
        else if (!(first_level0_dt_ <= timestepper_.level0_dt_shrink_max() * dt))
        {
            std::ostringstream ss;
            ss << std::setprecision(17) << "plamn: stable dt" << at() << " is " << dt
               << ", more than level0_dt_shrink_max = " << timestepper_.level0_dt_shrink_max()
               << " times smaller than the run's first (" << first_level0_dt_ << ")";
            throw std::runtime_error(ss.str());
        }
    }
    else if (auto const coarser = level_dts_[ln - 1];
             !(coarser <= timestepper_.fine_level_substeps_max() * dt))
    {
        std::ostringstream ss;
        ss << std::setprecision(17) << "plamn: stable dt" << at() << " is " << dt
           << ", more than fine_level_substeps_max = " << timestepper_.fine_level_substeps_max()
           << " times smaller than on level " << ln - 1 << " (" << coarser << ")";
        throw std::runtime_error(ss.str());
    }
    return level_dts_[ln] = dt;
}

// a constant dt: the input's dt / time_ratio per level; adaptive: level 0 its step's, a finer
//  level its stable dt, at most its coarser level's step
template<std::size_t dim>
double HierarchyStepper<dim>::next_dt_(std::size_t const ln, damn::amr::Step const& step, auto& ops)
{
    if (!timestepper_.adaptive())
    {
        if (level_dts_.empty())
        {
            level_dts_.push_back(timestepper_.dt());
            for (int l = 1; l < max_levels_; ++l)
                level_dts_.push_back(level_dts_.back() / time_ratio_);
        }
        return level_dts_.at(ln);
    }
    if (ln == 0)
        return step.dt;
    return std::min(step.coarse_dt, stable_dt_(ln, step.t + step.dt, ops));
}

} // namespace plamn

#endif /*PLAMN_SIMULATOR_HIERARCHY_STEPPER_HPP*/
