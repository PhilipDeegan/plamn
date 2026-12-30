#ifndef PLAMN_SIMULATOR_SIMULATOR_ADVANCE_HPP
#define PLAMN_SIMULATOR_SIMULATOR_ADVANCE_HPP

// plamn::Simulator: time refined advance, SolverPPC per level, synchronization and reflux
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

#include "plamn/core/data/grid/ghost_width_calculator.hpp"
#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn/core/numerics/stable_dt/mhd.hpp"
#include "plamn/core/numerics/stable_dt/particles.hpp"
#include "plamn/core/numerics/stable_dt/whistler.hpp"

#include "plamn/amr/tagging.hpp"

#include "plamn/models/mhd/patch.hpp"

#include "plamn/solver/advance.hpp"
#include "plamn/solver/hybrid/advance.hpp" // IWYU pragma: keep (solver::advance of a hybrid level: a dependent call)
#include "plamn/solver/hybrid/electron/closures.hpp"
#include "plamn/solver/hybrid/level_steps.hpp"
#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/mhd/level_steps.hpp"
#include "plamn/solver/mhd/model.hpp"
#include "plamn/solver/models.hpp"
#include "plamn/solver/work_timeline.hpp"

#include "plamn/input/regrid.hpp"
#include "plamn/load_balancer/rebalance.hpp"
#include "plamn/timestepper/timestepper.hpp"

#include "plamn/simulator/coupling.hpp"
#include "plamn/simulator/coupling_spec.hpp"
#include "plamn/simulator/simulator.hpp" // IWYU pragma: keep (the class)
#include "plamn/simulator/work_mode.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/coupling.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/neighbours.hpp"
#include "damn/amr/time_refinement.hpp"
#include "damn/comm/def.hpp"
#include "damn/comm/reduce.hpp"
#include "damn/core/data/clusters.hpp"
#include "damn/core/data/grid/level_fields.hpp"
#include "damn/core/def.hpp"
#include "damn/core/logger.hpp"

#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::solver::hybrid
{
template<std::size_t dim>
struct LagSteps;
} // namespace plamn::solver::hybrid
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

namespace plamn
{
template<auto opts>
void Simulator<opts>::step_model_(std::size_t const ln, auto&& hybrid, auto&& mhd)
{
    models_.visit(ln, [&](auto& model) {
        using Model_t = std::remove_cvref_t<decltype(model)>;
        if constexpr (solver::is_hybrid_model_v<Model_t>)
            hybrid(model);
        else if constexpr (solver::is_mhd_model_v<Model_t>)
            mhd(model, mhd_level_(ln));
        // fully kinetic: one level (Models::set_levels), no coarser or finer level to step with
    });
}

// this rank's bound of level ln, by its model: hybrid the whistler bound, MHD fast + Hall and the
//  diffusive one (-1: a non-finite MHD wave speed, logged)
template<auto opts>
double Simulator<opts>::level_bound_(std::size_t const ln, timestepper::CFL const& cfl)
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
        else if constexpr (solver::is_fk_model_v<std::remove_cvref_t<decltype(model)>>)
            // light: cfl.wave / (c sqrt(sum 1/dx^2)); the particles as a hybrid level's
            fk_level_(ln).per_patch([&](auto& patch) {
                double inv2 = 0;
                for (auto const dx : patch.layout.dx)
                    inv2 += 1 / (dx * dx);
                level = std::min(level, cfl.wave / (model.input.c_over_va * std::sqrt(inv2)));
                if (cfl.particles > 0)
                    patch.for_each_species([&](auto& species) {
                        for (std::size_t pop = 0; pop < species.populations.size(); ++pop)
                            level = std::min(
                                level,
                                core::particles_dt(
                                    patch.layout.dx,
                                    species.particles(patch, core::ParticleArray::domain, pop),
                                    cfl.particles));
                    });
            });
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

template<auto opts>
void Simulator<opts>::start_stepping_()
{
    for (auto& level : hierarchy_.levels)
        level.substep_weight = 0;
    StepOps ops{*this};
    stepper_.start(ops);
}

template<auto opts>
double Simulator<opts>::advance()
{
    return advance([](StepOps& ops) -> StepOps& { return ops; });
}

template<auto opts>
double Simulator<opts>::advance(auto&& wrap)
{
    DAMN_LOG_SCOPE(1, "Simulator::advance");
    if (!isInitialized_)
        throw std::runtime_error("plamn Simulator: initialize() first");
    if (advancing_) // a step hook's advance() would take this step's stage driver
        throw std::logic_error("plamn Simulator::advance: within an advance");
    advancing_ = true;
    struct Advancing
    {
        bool& on;
        ~Advancing() { on = false; }
    } const advancing{advancing_};

    auto const& now = stepper_.time();
    if constexpr (Models_t::hybrid_on) // load balancing: by the hybrid levels' particles
        if (load_balancer::should_rebalance(lb_, hierarchy_, models_, now.steps,
                                            tagging_.has_value()))
        {
            solver::TimelinePhase const in{&timeline_, 0, "level", "rebalance"};
            rebalance_(now.t);
        }

    StepOps ops{*this};
    decltype(auto) wrapped = wrap(ops);
    // the substeps' split: SAMRAI's, grow_dt 1e3
    auto const dt = stepper_.advance(hierarchy_.boxes, wrapped,
                                     {.time_ratio  = time_ratio(),
                                      .time_ratios = damn::amr::cartesian::time_ratios(hierarchy_),
                                      .regrid_interval = regrid_interval_,
                                      .grow_dt         = 1e3});
    if (regrid_mode_ == RegridMode::normal and tagging_ and now.steps % regrid_interval_ == 0)
    {
        solver::TimelinePhase const in{&timeline_, 0, "level", "regrid"};
        regrid_(now.t);
    }
    if (lb_.log.every > 0 and now.steps % lb_.log.every == 0)
        record_decomposition_("sample", now.t, /*always=*/true);
    return dt;
}

template<auto opts>
auto Simulator<opts>::step_clusters_(std::size_t const ln)
    -> std::vector<std::vector<std::size_t>> const&
{
    auto constexpr none = std::numeric_limits<std::uint64_t>::max();
    if (step_clusters_of_.size() <= ln) // every level's: a level's step keeps a pointer in
        step_clusters_of_.resize(std::max<std::size_t>(ln + 1, hierarchy_.boxes.max_levels),
                                 {none, none, {}});
    auto& [generation, finer, of] = step_clusters_of_[ln];
    // coupling: the finer level's too (its regrid moves the split)
    auto const finer_now = shape_.clusters.mode == damn::core::ClustersMode::coupling
                                   and ln + 1 < hierarchy_.levels.size()
                               ? hierarchy_.levels[ln + 1].generation
                               : none;
    if (generation != hierarchy_.levels[ln].generation or finer != finer_now)
    {
        of         = clusters(ln);
        generation = hierarchy_.levels[ln].generation;
        finer      = finer_now;
    }
    return of;
}

template<auto opts>
auto Simulator<opts>::lag_steps_(std::size_t const ln) -> solver::hybrid::LagSteps<dimension>*
{
    if (shape_.clusters.mode != damn::core::ClustersMode::coupling
        or shape_.clusters.template get<damn::core::ClustersMode::coupling>().lag == 0)
        return nullptr;
    if (lag_steps_of_.size() <= ln) // every level's: a level's step keeps a pointer in
        lag_steps_of_.resize(std::max<std::size_t>(ln + 1, hierarchy_.boxes.max_levels));
    auto const& [generation, finer, _]        = step_clusters_of_.at(ln);
    auto& [kept_generation, kept_finer, kept] = lag_steps_of_[ln];
    if (kept_generation == generation and kept_finer == finer and kept)
        return &*kept;
    kept_generation = generation;
    kept_finer      = finer;
    kept.reset();
    // every rank's alike, whatever patches it holds: the subgraphs' keep is too
    auto const region = coupled_region_(ln, coupling_margin_());
    if (region.empty())
        return nullptr;
    auto const first = [&](auto const& patch) { return in_region_(patch.box, region); };
    auto const& n    = hierarchy_.levels[ln].links.neighbours;
    auto& steps      = kept.emplace();
    steps.lag        = shape_.clusters.template get<damn::core::ClustersMode::coupling>().lag;
    // retune: the first step in lockstep, timed
    steps.tuning.lagged
        = shape_.clusters.template get<damn::core::ClustersMode::coupling>().retune == 0;
    steps.quantum       = work_groups_.quantum;
    steps.tasks         = (work_groups_.coarse_chunks ? work_groups_.coarse_chunks : 4)
                          * std::max<std::size_t>(work_groups_.finer + work_groups_.coarse, 1);
    steps.neighbours[0] = damn::amr::subgraph(
        n, [&](auto const& dst, auto const& src) { return first(dst) and first(src); });
    steps.neighbours[1]
        = damn::amr::subgraph(n, [&](auto const& dst, auto const&) { return !first(dst); });
    steps.neighbours[2] = damn::amr::subgraph(
        n, [&](auto const& dst, auto const& src) { return first(dst) and !first(src); });
    // the border, every rank's: a flag per patch of the level
    std::vector<int> border(n.built_on.size(), 0);
    std::map<std::uint32_t, std::size_t> at;
    for (std::size_t j = 0; j < n.built_on.size(); ++j)
        at[n.built_on[j].id] = j;
    for (std::size_t i = 0; i < n.local.size(); ++i)
    {
        bool const in = first(n.local[i]);
        steps.patches[in ? 0 : 1].push_back(i);
        if (in and std::ranges::any_of(n.of[i], [&](auto const& l) { return !first(l.patch); }))
        {
            steps.border.push_back(i);
            border[at.at(n.local[i].id)] = 1;
        }
    }
    damn::comm::all_reduce(std::span{border}, damn::comm::Op::max);
    auto const on_border = [&](auto const& patch) { return border[at.at(patch.id)] != 0; };
    for (auto const i : steps.patches[0])
        if (on_border(n.local[i])
            or std::ranges::any_of(n.of[i], [&](auto const& l) { return on_border(l.patch); }))
            steps.reached.push_back(i);
    steps.neighbours[3] = damn::amr::subgraph(
        n, [&](auto const& dst, auto const& src) { return first(dst) and on_border(src); });
    return &steps;
}

template<auto opts>
std::vector<std::uint8_t> Simulator<opts>::coupled(std::size_t const ln)
{
    return coupled_of_(ln, clusters(ln));
}

template<auto opts>
auto Simulator<opts>::coupled_of_(std::size_t const ln,
                                  std::vector<std::vector<std::size_t>> const& clusters)
    -> std::vector<std::uint8_t>
{
    std::vector<std::uint8_t> out(clusters.size(), 0);
    auto const region = coupled_region_(ln, 0);
    if (region.empty())
        return out;
    models_.visit(ln, [&](auto& model) {
        auto const& patches = model.levels[static_cast<int>(ln)].patches;
        for (std::size_t c = 0; c < clusters.size(); ++c)
            out[c] = std::ranges::any_of(
                clusters[c], [&](auto const i) { return in_region_(patches[i].box, region); });
    });
    return out;
}

template<auto opts>
bool Simulator<opts>::in_region_(Box_t const& box, std::vector<Box_t> const& region)
{
    return std::ranges::any_of(region, [&](auto const& r) { return static_cast<bool>(box * r); });
}

// the stages of lag (lag's, else a phase's: predictor 2 and the corrector, 6) times
//  the cells a stage reaches: a particle's jump, or the interpolation stencil's reach
template<auto opts>
void Simulator<opts>::progress_lagged_(std::size_t const ln)
{
    if constexpr (Models_t::hybrid_on)
    {
        if (ln >= lag_steps_of_.size())
            return;
        auto& kept = std::get<2>(lag_steps_of_[ln]);
        if (!kept)
            return;
        auto& tuning = kept->tuning;
        if (tuning.lagged)
            ++tuning.finer;
        if (!kept->run)
            return;
        auto n = work_groups_.segments;
        if (n == 0) // their cost in even shares over the finer steps (the last lagged step's
        {           //  count, else 2): the segments whose copy is due by this one's share
            auto const finer = std::max<std::size_t>(tuning.finer_seen, 2);
            auto const& segs = kept->segments;
            double total = 0, done = 0;
            for (std::size_t k = 0; k < segs.size(); ++k)
                (k < kept->next ? done : total) += segs[k].cost;
            total += done;
            double const due = total * static_cast<double>(std::min(tuning.finer, finer))
                               / static_cast<double>(finer);
            for (auto k = kept->next; k < segs.size() and done + segs[k].cost <= due * (1 + 1e-9);
                 ++k, ++n)
                done += segs[k].cost;
        }
        auto level = hybrid_level_(ln);
        level.lag  = &*kept;
        solver::hybrid::progress_lagged<opts>(level, n);
    }
}

template<auto opts>
void Simulator<opts>::finer_step_done_(std::size_t const ln)
{
    if constexpr (Models_t::hybrid_on)
    {
        if (ln == 0 or ln - 1 >= lag_steps_of_.size() or ln >= step_started_at_.size())
            return;
        if (auto& kept = std::get<2>(lag_steps_of_[ln - 1]); kept)
        {
            if (!kept->tuning.lagged) // counted by progress_lagged_ when lagged
                ++kept->tuning.finer;
            kept->tuning.finer_seconds
                += std::chrono::duration<double>(std::chrono::steady_clock::now()
                                                 - step_started_at_[ln])
                       .count();
        }
    }
}

template<auto opts>
void Simulator<opts>::step_started_(std::size_t const ln)
{
    if (step_started_at_.size() <= ln)
        step_started_at_.resize(ln + 1);
    step_started_at_[ln] = std::chrono::steady_clock::now();
}

template<auto opts>
void Simulator<opts>::retune_lag_(std::size_t const ln)
{
    if constexpr (Models_t::hybrid_on)
    {
        if (shape_.clusters.mode != damn::core::ClustersMode::coupling or ln >= lag_steps_of_.size()
            or ln >= step_started_at_.size())
            return;
        auto& kept = std::get<2>(lag_steps_of_[ln]);
        if (!kept) // every rank's alike (lag_steps_)
            return;
        auto& tuning     = kept->tuning;
        auto const finer = tuning.finer;
        if (tuning.lagged)
            tuning.finer_seen = finer;
        tuning.finer             = 0;
        auto const finer_seconds = std::exchange(tuning.finer_seconds, 0);
        auto const every
            = shape_.clusters.template get<damn::core::ClustersMode::coupling>().retune;
        if (every == 0 and !lag_log_)
            return;
        double seconds
            = std::chrono::duration<double>(std::chrono::steady_clock::now() - step_started_at_[ln])
                  .count();
        if (hierarchy_.n_ranks > 1)
            seconds = damn::comm::max(seconds);
        if (lag_log_ and hierarchy_.rank == 0)
        {
            double tasks = 0;
            for (auto const s : kept->seconds)
                tasks += s;
            std::fprintf(stderr,
                         "plamn lag L%zu: %s step %.4f s; finer steps %zu, %.4f s each; held back "
                         "tasks %zu, %.4f s summed\n",
                         ln, tuning.lagged ? "lagged" : "lockstep", seconds, finer,
                         finer ? finer_seconds / static_cast<double>(finer) : 0.0,
                         kept->seconds.size(), tasks);
        }
        if (every == 0)
            return;
        tuning.seconds[tuning.lagged ? 1 : 0] = seconds;
        auto const phase                      = ++tuning.steps % every;
        tuning.lagged = phase == 0   ? false
                        : phase == 1 ? true
                                     : tuning.seconds[1] <= tuning.seconds[0];
    }
}

template<auto opts>
void Simulator<opts>::finish_lagged_(std::size_t const ln)
{
    if constexpr (Models_t::hybrid_on)
    {
        if (ln >= lag_steps_of_.size())
            return;
        auto& kept = std::get<2>(lag_steps_of_[ln]);
        if (!kept or !(kept->pending or kept->run))
            return;
        auto level = hybrid_level_(ln);
        level.lag  = &*kept;
        solver::hybrid::finish_lagged<opts>(models_.hybrid, level);
    }
}

template<auto opts>
int Simulator<opts>::coupling_margin_() const
{
    auto const& spec = shape_.clusters.template get<damn::core::ClustersMode::coupling>();
    if (spec.margin >= 0)
        return spec.margin;
    auto const stages    = spec.lag ? spec.lag : std::size_t{6};
    auto constexpr reach = [] { // no particles (MHD only): a cell a stage
        if constexpr (interp_order > 0)
            return std::max(core::particle_allowed_cell_jump,
                            core::stencilReach<static_cast<std::uint32_t>(interp_order)>());
        else
            return std::uint32_t{1};
    }();
    return static_cast<int>(stages * reach);
}

template<auto opts>
auto Simulator<opts>::coupled_region_(std::size_t const ln, int const margin) -> std::vector<Box_t>
{
    auto const& levels = hierarchy_.boxes.levels;
    if (ln + 1 >= levels.size() or levels[ln + 1].patches.empty())
        return {};
    std::vector<Box_t> finer;
    for (auto const& p : levels[ln + 1].patches)
        finer.push_back(p.box);
    auto band = coupling_().band; // none: what the model's refines read, its ghost width + 1
    if (band < 0)
        band = Models_t::field_ghost_width + 1;
    return damn::amr::coupled_region(hierarchy_.boxes, static_cast<int>(ln), finer, band + margin);
}

template<auto opts>
std::vector<std::vector<std::size_t>> Simulator<opts>::clusters(std::size_t const ln)
{
    using Key = damn::core::ClusterKey<dimension>;
    std::vector<std::vector<std::size_t>> out;
    if (shape_.clusters.mode == damn::core::ClustersMode::coupling)
    {
        auto const region = coupled_region_(ln, coupling_margin_());
        std::array<std::vector<std::size_t>, 2> split; // coupled, decoupled
        models_.visit(ln, [&](auto& model) {
            auto const& patches = model.levels[static_cast<int>(ln)].patches;
            for (std::size_t i = 0; i < patches.size(); ++i)
                split[in_region_(patches[i].box, region) ? 0 : 1].push_back(i);
        });
        for (auto& c : split)
            if (!c.empty())
                out.push_back(std::move(c));
        return out;
    }
    std::vector<Key> keys;
    models_.visit(ln, [&](auto& model) {
        auto const& patches = model.levels[static_cast<int>(ln)].patches;
        for (std::size_t i = 0; i < patches.size(); ++i)
        {
            auto const key = damn::core::cluster_key(&shape_.clusters, patches[i].box, i);
            auto const at  = std::ranges::find(keys, key);
            if (at == keys.end())
            {
                keys.push_back(key);
                out.push_back({i});
            }
            else
                out[static_cast<std::size_t>(std::distance(keys.begin(), at))].push_back(i);
        }
    });
    return out;
}

// SAMRAI's TimeRefinementIntegrator::atRegridPoint / coarserLevelRegridsToo: level ln regrids its
//  finer levels after every regrid_interval_-th of its steps within the coarser level's step
//  (level 0: its steps), if it can have a finer level, unless that is its last substep and the
//  coarser level regrids then too (which regrids them all)
template<auto opts>
void Simulator<opts>::after_step_(int const ln, double const t, bool const last)
{
    if (regrid_mode_ == RegridMode::normal)
        return;
    auto const steps = [&](int const l) { // level 0: this step not counted yet (advance())
        auto const& now = stepper_.time();
        return l == 0 ? now.steps + 1 : now.level_steps.at(static_cast<std::size_t>(l));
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
    if (tagging_ and regrid_mode_ == RegridMode::automatic)
    {
        if (auto const root = auto_root_(ln))
        {
            regrid_(t, *root, /*always=*/true); // the root's moments and finer rebuilt
            rebuild_moments_(ln, *root - 1);    // the coarser ones' down to ln: ln's totals
        }
    }
    else if (tagging_)
        regrid_(t, ln, /*always=*/true);
    else if (stepper_.time().steps == 0) // refinement boxes: level 0's first step only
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
    DAMN_SUPER_DEBUG_DO(hierarchy::sums(hierarchy_, models_, ln, "start", t);)
    models_.visit(ln, [&](auto& model) {
        if constexpr (solver::is_mhd_model_v<std::remove_cvref_t<decltype(model)>>)
        {
            if (stage_driver_)
                throw std::runtime_error("plamn step stages: a hybrid level's, not MHD level "
                                         + std::to_string(ln) + "'s");
            auto level = mhd_level_(ln);
            solver::advance(model, level, t, t + dt);
        }
        else if constexpr (solver::is_fk_model_v<std::remove_cvref_t<decltype(model)>>)
            solver::fully_kinetic::advance(model, fk_level_(ln), t, dt);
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
        using Model_t = std::remove_cvref_t<decltype(model)>;
        if constexpr (solver::is_hybrid_model_v<Model_t>)
            solver::hybrid::prepare_step(model, hybrid_level_(l));
        else if constexpr (solver::is_fk_model_v<Model_t>)
            return; // the step keeps no state from its start: one level, nothing refluxed
        else if (ln + 1 < hierarchy_.boxes.max_levels)
        // the state at the step's start, every point: the
        //  reflux redoes the step from it, so only a level that can have a finer one (one
        //  made by a regrid after this is still refluxed at the step's end)
        {
            auto level = mhd_level_(l);
            damn::core::level_copy<opts.alloc_mode>(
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
    auto const ln    = static_cast<std::size_t>(level_number);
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
