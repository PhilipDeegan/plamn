#ifndef PLAMN_SIMULATOR_SIMULATOR_ADVANCE_HPP
#define PLAMN_SIMULATOR_SIMULATOR_ADVANCE_HPP

// plamn::Simulator: time refined advance, SolverPPC per level, synchronization and reflux
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

#include "plamn/core/data/field/level_fields.hpp"
#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn/core/numerics/stable_dt/mhd.hpp"
#include "plamn/core/numerics/stable_dt/particles.hpp"
#include "plamn/core/numerics/stable_dt/whistler.hpp"

#include "plamn/amr/tagging.hpp"

#include "plamn/models/mhd/patch.hpp"

#include "plamn/solver/advance.hpp"
#include "plamn/solver/hybrid/electron/closures.hpp"
#include "plamn/solver/hybrid/level_steps.hpp"
#include "plamn/solver/mhd/level_steps.hpp"
#include "plamn/solver/models.hpp"

#include "plamn/load_balancer/rebalance.hpp"

#include "plamn/simulator/coupling.hpp"
#include "plamn/simulator/coupling_spec.hpp"
#include "plamn/simulator/simulator.hpp" // IWYU pragma: keep (the class)
#include "plamn/simulator/timestepper.hpp"

#include "damn/amr/hierarchy.hpp"
#include "damn/amr/time_refinement.hpp"
#include "damn/comm/reduce.hpp"
#include "damn/core/def.hpp"
#include "damn/core/logger.hpp"

#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <vector>
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

namespace plamn
{
template<auto opts>
void Simulator<opts>::step_model_(std::size_t const ln, auto&& hybrid, auto&& mhd)
{
    models_.visit(ln, [&](auto& model) {
        if constexpr (solver::is_hybrid_model_v<std::remove_cvref_t<decltype(model)>>)
            hybrid(model);
        else
            mhd(model, mhd_level_(ln));
    });
}

// this rank's bound of level ln, by its model: hybrid the whistler bound, MHD fast + Hall and the
//  diffusive one (-1: a non-finite MHD wave speed, logged)
template<auto opts>
double Simulator<opts>::level_bound_(std::size_t const ln, Timestepper::CFL const& cfl)
{
    double level = std::numeric_limits<double>::max();
    models_.visit(ln, [&](auto& model) {
        if constexpr (solver::is_mhd_model_v<std::remove_cvref_t<decltype(model)>>)
        {
            core::MHDStableDt const in{.gamma         = model.gamma,
                                       .resistivity   = model.resistivity,
                                       .hall          = model.hall,
                                       .cfl_wave      = cfl.wave,
                                       .cfl_diffusive = cfl.diffusive};
            for (auto& patch : model.levels[static_cast<int>(ln)].data)
            {
                auto const& u = patch->states[0];
                level
                    = std::min(level, core::mhd_dt(patch->layout, u.rho, u.rhoV, u.B, u.Etot, in));
            }
        }
        else
            hybrid_level_(ln).per_patch([&](auto& patch) {
                level = std::min(
                    level, core::whistler_dt(patch.layout, patch.massDensity, patch.emB, cfl.wave));
                if (cfl.particles > 0) // no domain particle further than cfl * the cell jump
                    for (std::size_t pop = 0; pop < patch.populations.size(); ++pop)
                        level = std::min(
                            level,
                            core::particles_dt(patch.layout.dx,
                                               patch.particles(core::ParticleArray::domain, pop),
                                               cfl.particles));
            });
    });
    return level;
}

// a level's stable dt over the ranks, with the adaptive run stops: a non-finite wave speed, level
//  0's dt more than level0_dt_shrink_max times under the run's first one, a finer level's more
//  than fine_level_substeps_max times under its coarser level's last
template<auto opts>
double Simulator<opts>::level_stable_dt_(std::size_t const ln, double const t)
{
    auto const local = level_bound_(ln, timestepper_.cfl());
    auto const dt    = hierarchy_.n_ranks > 1 ? damn::comm::min(local) : local;
    auto const at    = [&] {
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

// the adaptive dt of a step: level 0's stable dt (its finer levels step at their own, next_dt_)
template<auto opts>
double Simulator<opts>::stable_dt_(Timestepper::CFL const&)
{
    return level_stable_dt_(0, currentTime_);
}

template<auto opts>
double Simulator<opts>::next_dt_(int const level_number, damn::amr::Step const& step)
{
    auto const ln = static_cast<std::size_t>(level_number);
    if (!timestepper_.adaptive())
    {
        if (level_dts_.empty()) // the table, from the input's dt: dt / time_ratio per level
        {
            level_dts_.push_back(timestepper_.dt());
            for (int l = 1; l < hierarchy_.boxes.max_levels; ++l)
                level_dts_.push_back(level_dts_.back() / time_ratio());
        }
        return level_dts_.at(ln);
    }
    if (ln == 0)
        return step.dt;
    return std::min(step.coarse_dt, level_stable_dt_(ln, step.t + step.dt));
}

template<auto opts>
double Simulator<opts>::advance()
{
    DAMN_LOG_SCOPE(1, "Simulator::advance");
    if (!isInitialized_)
        throw std::runtime_error("plamn Simulator: initialize() first");

    if constexpr (Models_t::hybrid_on) // load balancing: by the hybrid levels' particles
        if (load_balancer::should_rebalance(lb_, hierarchy_, models_, steps_, tagging_.has_value()))
            rebalance_(currentTime_);

    dt_ = timestepper_.next([&](auto const& cfl) { return stable_dt_(cfl); });
    if (!(dt_ > 0))
    {
        std::ostringstream ss;
        ss << std::setprecision(17) << "plamn: zero-length step on level 0 at t = " << currentTime_;
        throw std::runtime_error(ss.str());
    }
    if (!stepping_) // the substeps' split (SAMRAI's, grow_dt 1e3)
    {
        stepping_.emplace(damn::amr::TimeRefinementOptions{
            .time_ratio = time_ratio(), .regrid_interval = regrid_interval_, .grow_dt = 1e3});
        if (restored_stepping_) // a restart: the split continues as it was
        {
            stepping_->restore(*restored_stepping_);
            restored_stepping_.reset();
        }
    }
    substep_dts_.clear();
    Hooks hooks{*this};
    stepping_->advance(hierarchy_.boxes, hooks, currentTime_, dt_);
    currentTime_ = timestepper_.end_step();
    ++steps_;
    ++stepsTaken_;
    if (regrid_mode_ == RegridMode::normal and tagging_ and steps_ % regrid_interval_ == 0)
        regrid_(currentTime_);
    if (lb_.log.every > 0 and steps_ % lb_.log.every == 0)
        record_decomposition_("sample", currentTime_, /*always=*/true);
    return dt_;
}

// SAMRAI's TimeRefinementIntegrator::atRegridPoint / coarserLevelRegridsToo: level ln regrids its
//  finer levels after every regrid_interval_-th of its steps within the coarser level's step
//  (level 0: its steps), if it can have a finer level, unless that is its last substep and the
//  coarser level regrids then too (which regrids them all)
template<auto opts>
void Simulator<opts>::after_step_(int const ln, double const t, bool const last)
{
    if (regrid_mode_ != RegridMode::high)
        return;
    auto const steps = [&](int const l) { // level 0: this step not counted yet (advance())
        return l == 0 ? steps_ + 1 : level_steps_.at(static_cast<std::size_t>(l));
    };
    auto const at_regrid_point = [&](int const l) {
        return l + 1 < hierarchy_.boxes.max_levels and steps(l) > 0
               and steps(l) % regrid_interval_ == 0;
    };
    if (!at_regrid_point(ln) or (ln > 0 and last and at_regrid_point(ln - 1)))
        return;
    regrid_after_step_(ln, t);
}

template<auto opts>
void Simulator<opts>::regrid_after_step_(int const ln, double const t)
{
    if (tagging_)
        regrid_(t, ln, /*always=*/true);
    else if (steps_ == 0) // refinement boxes: level 0's first step only
        for (int fine = ln + 1; fine < static_cast<int>(hierarchy_.levels.size()); ++fine)
        {
            std::vector<Box_t> boxes;
            for (auto const& p : hierarchy_.boxes.levels[fine].patches)
                boxes.push_back(p.box);
            regrid_level_(fine, boxes, t, /*keep_finer=*/true);
        }
    DAMN_SUPER_DEBUG_DO(for (auto l = static_cast<std::size_t>(ln); l < hierarchy_.levels.size();
                             ++l) hierarchy::sums(hierarchy_, models_, l, "regridded", t);)
}

template<auto opts>
void Simulator<opts>::advance_level_(int const level_number, damn::amr::Step const& step)
{
    auto const ln                        = static_cast<std::size_t>(level_number);
    auto const t                         = step.t;
    auto const dt                        = step.dt;
    hierarchy_.levels[ln].substep_weight = step.coarse_dt > 0 ? step.dt / step.coarse_dt : 0.;
    substep_dts_.resize(std::max(substep_dts_.size(), ln + 1));
    substep_dts_[ln].push_back(dt);
    level_steps_.resize(std::max(level_steps_.size(), ln + 1));
    ++level_steps_[ln];
    DAMN_SUPER_DEBUG_DO(hierarchy::sums(hierarchy_, models_, ln, "start", t);)
    models_.visit(ln, [&](auto& model) {
        if constexpr (solver::is_mhd_model_v<std::remove_cvref_t<decltype(model)>>)
        {
            auto level = mhd_level_(ln);
            solver::advance(model, level, t, t + dt);
        }
        else
        {
            lb_.log.timing = !lb_.log.path.empty();
            solver::advance(model, hybrid_level_(ln), t, dt);
            lb_.log.timing = false;
        }
    });
    if (external_field_ and external_field_->depends_on_time())
        set_external_field_(ln, t + dt);
    DAMN_SUPER_DEBUG_DO(hierarchy::sums(hierarchy_, models_, ln, "end", t);)
    if (ln + 1 == hierarchy_.levels.size()) // the finest; coarser ones after their synchronization
        substep_end_(ln, t + dt);

    // the finest level's share of the coarser level's reflux, per substep, weighted by its share
    //  of the coarser level's step (coarser finer levels accumulate theirs when synchronized)
    if (ln > 0 and ln + 1 == hierarchy_.levels.size())
        step_model_(
            ln,
            [&](auto& model) {
                solver::hybrid::accumulate_flux_sum(model, hybrid_level_(ln),
                                                    hierarchy_.levels[ln].substep_weight);
                if (models_.is_mhd(ln - 1) and simulator::coupling::refluxes(coupling_spec_))
                    accumulate_reflux_(ln, t + dt, hierarchy_.levels[ln].substep_weight);
            },
            [&](auto& model, auto level) {
                solver::mhd::accumulate_flux_sum(model, level,
                                                 hierarchy_.levels[ln].substep_weight);
            });
}

template<auto opts>
void Simulator<opts>::prepare_step_(int const ln, double const t)
{
    auto const l               = static_cast<std::size_t>(ln);
    hierarchy_.levels[l].old_t = t;
    models_.visit(l, [&](auto& model) {
        if constexpr (solver::is_hybrid_model_v<std::remove_cvref_t<decltype(model)>>)
            solver::hybrid::prepare_step(model, hybrid_level_(l));
        else if (ln + 1 < hierarchy_.boxes.max_levels)
        // the state at the step's start, every point: the
        //  reflux redoes the step from it, so only a level that can have a finer one (one
        //  made by a regrid after this is still refluxed at the step's end)
        {
            auto level = mhd_level_(l);
            core::level_copy<opts.alloc_mode>(
                level,
                [](auto& patch, auto& f) {
                    for (auto* g : {&patch.old.rho, &patch.old.Etot})
                        f.add(*g);
                    f.add(patch.old.rhoV);
                    f.add(patch.old.B);
                },
                [](auto& patch, auto& f) {
                    auto& u = patch.states[0];
                    for (auto* g : {&u.rho, &u.Etot})
                        f.add(*g);
                    f.add(u.rhoV);
                    f.add(u.B);
                });
            models::keep_E_old<opts>(level); // under a hybrid level: its E ghosts in time
        }
    });
}

// the coarser level is at coarse_t + coarse_dt
template<auto opts>
void Simulator<opts>::first_step_(int const level_number, double, double const coarse_t,
                                  double const coarse_dt)
{
    auto const ln = static_cast<std::size_t>(level_number);
    level_steps_.resize(std::max(level_steps_.size(), ln + 1));
    level_steps_[ln] = 0; // SAMRAI counts a level's steps within the coarser level's step
    auto& l          = hierarchy_.levels[ln];
    l.coarse_t       = coarse_t;
    l.coarse_dt      = coarse_dt;
    l.ghosts_swapped = false;
    step_model_(
        ln,
        [&](auto& model) {
            if (!models_.is_mhd(ln - 1))
                return solver::hybrid::first_step(model, hybrid_level_(ln));
            // over MHD: the new level ghosts spawned from its state at the step's end
            hybrid_level_(ln).per_patch([](auto& patch) {
                for (auto& pop : patch.ions)
                    pop.levelGhostParticlesNew().clear();
                for (auto& e : patch.fluxSumE)
                    e.zero();
                if (patch.reflux_sums)
                    for (auto& faces : *patch.reflux_sums)
                        for (auto& g : faces)
                            g.fill(0.);
            });
            if (simulator::coupling::refluxes(coupling_spec_)
                and coupling_spec_.area == simulator::coupling::Area::boundary)
            {
                coupling_edge_.emplace();
                coupling_edge_->cells.clear();
                for (auto const& patch : hierarchy_.boxes.levels[ln].patches)
                    coupling_edge_->cells.push_back(patch.box);
                coupling_edge_->domain   = damn::amr::level_domain(hierarchy_.boxes, ln);
                coupling_edge_->periodic = hierarchy_.boxes.periodic;
            }
            mhd_prims_over_(ln, /*interior=*/false);
            spawn_level_ghosts_(ln, /*new_ghosts=*/true,
                                simulator::coupling::Salt::ghosts_new(coarse_t + coarse_dt));
        },
        [](auto& model, auto level) { solver::mhd::first_step(model, level); });
}

template<auto opts>
void Simulator<opts>::last_step_(int const ln)
{
    auto const l = static_cast<std::size_t>(ln);
    step_model_(
        l, [&](auto& model) { solver::hybrid::last_step(model, hybrid_level_(l)); },
        [](auto&, auto) {}); // MHD: nothing
    hierarchy_.levels[l].ghosts_swapped = true;
}

template<auto opts>
void Simulator<opts>::synchronize_over_mhd_(std::size_t const l, double const t)
{
    if constexpr (Models_t::hybrid_on and Models_t::mhd_on)
    {
        if (simulator::coupling::refluxes(coupling_spec_))
            reflux_to_mhd_(l, t); // the MHD level's own sum too, if it has a coarser
        else if (auto coarse = mhd_level_(l - 1); coarse.number() > 0)
            solver::mhd::accumulate_flux_sum(models_.mhd, coarse, coarse.substep_weight());
        if (simulator::coupling::syncs(coupling_spec_))
            sync_to_mhd_(l, t);
    }
}

template<auto opts>
void Simulator<opts>::synchronize_(int const ln, double const t)
{
    auto const l = static_cast<std::size_t>(ln);
    step_model_(
        l,
        [&](auto& model) {
            if (models_.is_mhd(l - 1)) // the coupling's feedback, as its spec picks
                return synchronize_over_mhd_(l, t);
            solver::hybrid::synchronize(model, hybrid_level_(l), t);
            // a hybrid level over MHD under this one: its share of the reflux, per its substep
            if (l >= 2 and models_.is_mhd(l - 2) and simulator::coupling::refluxes(coupling_spec_))
                accumulate_reflux_(l - 1, t, hierarchy_.levels[l - 1].substep_weight);
        },
        [&](auto& model, auto level) { solver::mhd::synchronize(model, level, t); });
    DAMN_SUPER_DEBUG_DO(hierarchy::sums(hierarchy_, models_, l - 1, "synchronized", t);
                        hierarchy::sums(hierarchy_, models_, l, "synchronized", t);)
    substep_end_(static_cast<std::size_t>(ln) - 1, t);
}

} // namespace plamn

#endif // PLAMN_SIMULATOR_SIMULATOR_ADVANCE_HPP
