#ifndef PLAMN_SOLVER_HYBRID_LEVEL_HPP
#define PLAMN_SOLVER_HYBRID_LEVEL_HPP

// what the hybrid model's solvers use of a level: its data, its patches' work (busy time into the
//  decomposition log while timed), its transfers and ghost fills over the hierarchy

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy
// IWYU pragma: no_forward_declare damn::amr::LevelRegion
// IWYU pragma: no_forward_declare damn::amr::LevelPair
// IWYU pragma: no_forward_declare damn::amr::DecompositionLog
// IWYU pragma: no_forward_declare plamn::solver::Models

#include "plamn/amr/level_pairs.hpp"
#include "plamn/amr/particle_access.hpp"
#include "plamn/amr/refine.hpp"

#include "plamn/models/hybrid/sets.hpp"

#include "plamn/hierarchy/ghosts.hpp"
#include "plamn/hierarchy/held_copy.hpp"
#include "plamn/hierarchy/sums.hpp"
#include "plamn/hierarchy/transfers.hpp"

#include "plamn/solver/hybrid/mhd_moment_ghosts.hpp"
#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/models.hpp"
#include "plamn/solver/work_mode.hpp"
#include "plamn/solver/work_timeline.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/copy_dao.hpp"
#include "damn/amr/decomposition_log.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/leases.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/unset_values.hpp"
#include "damn/amr/untiled.hpp"
#include "damn/core/def.hpp"
#include "damn/core/exec/executor.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/mpi/copy.hpp"
#include "damn/mpi/scope_timing.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/range.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace damn::amr
{
template<std::size_t dim>
struct Neighbours;
} // namespace damn::amr


namespace damn::mpi
{
class HeldCopy;
enum class Lane : std::uint8_t;
} // namespace damn::mpi

namespace plamn::solver::hybrid
{
struct StageDriver;
} // namespace plamn::solver::hybrid


namespace plamn::solver::hybrid::detail
{
// in a task of a level's executor: its patch work serial (a task does not wait on others)
inline thread_local bool in_task = false;
struct TaskScope
{
    TaskScope() { in_task = true; }
    ~TaskScope() { in_task = false; }
    TaskScope(TaskScope const&)            = delete;
    TaskScope& operator=(TaskScope const&) = delete;
};
} // namespace plamn::solver::hybrid::detail


namespace plamn::solver::hybrid
{
// clusters coupling lag: per cluster (the first, the rest) the level's neighbours its lagged
//  stages copy over (between the first's patches, into the rest's) and its local patches (none on
//  some ranks: their part in the copies still), then the links from the rest into the first
//  (the rest's border sums and leavers added late) and from the first's border into the first
//  (its late deposits' differences summed); the first's patches linked to the rest's (its border:
//  the stages redone there once the rest's are made) with their deposits before the sums (the
//  rest's sums' sources), and those linked to the border (reached: what a border difference
//  reaches); the rest's stages held back, of the step at t, dt
template<std::size_t dim>
struct LagSteps
{
    std::size_t lag = 0;
    std::array<damn::amr::Neighbours<dim>, 4> neighbours{};
    std::array<std::vector<std::size_t>, 2> patches{};
    std::vector<std::size_t> border{}, reached{};
    // per border patch and summed field: its deposits before the sums, scratch
    std::vector<std::vector<double>> deposits{}, summed{}, redeposited{};
    std::optional<std::array<double, 2>> pending{}; // t, dt
    // with an executor: the held back stages as segments (tasks, then a copy on the main thread),
    //  the next's tasks running (run), its copy and the next's tasks at progress_lagged (the same
    //  points on every rank: their copies in the same order as the others'); per patch list (the
    //  rest's, the border, reached) its tasks' patches, quantum a task
    struct Segment
    {
        damn::core::TaskGraph tasks{};
        std::function<void()> copy{};
        double cost = 0; // its tasks' (seconds, estimated)
    };
    // patches a task, 0: by particles (each list's in about tasks chunks); chunk_weight per list
    //  and chunk: its particles and cells; seconds: each task's of the last lagged step (the
    //  chain alike each step: a task's cost the next)
    std::size_t quantum = 0, tasks = 16;
    std::array<std::vector<double>, 3> chunk_weight{};
    std::vector<double> seconds{};
    std::vector<Segment> segments{};
    std::size_t next = 0;
    std::optional<damn::core::Executor::Run> run{};
    std::array<std::vector<std::vector<std::size_t>>, 3> chunks{};
    // clusters coupling retune (the Simulator's): whether this step is lagged, its coarse steps
    //  since built, the last lockstep's and lagged one's seconds; the finer level's steps in this
    //  and the last lagged step (segments spread over them)
    struct Tuning
    {
        bool lagged       = true;
        std::size_t steps = 0;
        std::array<double, 2> seconds{-1, -1};
        std::size_t finer = 0, finer_seen = 0;
        double finer_seconds = 0; // the finer level's steps' in this coarse step
    };
    Tuning tuning{};
};

template<auto opts>
struct HybridLevel
{
    static constexpr std::size_t dimension = opts.dimension;

    damn::amr::cartesian::Hierarchy<dimension>& hierarchy;
    Models<opts>& models;
    damn::amr::DecompositionLog<dimension>& log;
    std::size_t ln;
    WorkModeSpec const* work_mode = nullptr; // none: whole_patch
    WorkTimeline* timeline        = nullptr; // none, or off: no timeline
    // a cluster's local patches (cluster_of): the patch work and level transforms on them only,
    //  no copies (a level's); none: the level
    std::vector<std::size_t> const* only = nullptr;
    // a cluster whose sets hold other patches too (mode coupling: one sets object a level): a
    //  set's regions are not the cluster's, per patch slices instead (level_transform::per_sets)
    bool shares_sets = false;
    // the deposits keep the particles that left the patches (patch ghosts), else dropped: a
    //  cluster whose leavers into the rest are gathered after its deposits (clusters coupling
    //  lag 4)
    bool keep_leavers = false;
    // the patch work as tasks of group (its threads' first) of executor, driven by this thread
    //  (Simulator: work_mode groups); in a task: serial. None: the thread pools
    damn::core::Executor* executor = nullptr;
    std::size_t group              = 0;
    // tasks of executor a patch work (patches of about equal weight: particles and cells), 0: a
    //  task a patch
    std::size_t chunk_tasks = 0;
    // the level's step a cluster at a time, these its clusters (each's patches), the copies
    //  between the level's: work_mode/clusters (doc/simulator/work_mode.md); none: the level at
    //  once
    std::vector<std::vector<std::size_t>> const* clusters = nullptr;
    // its step's stages run by this (python's step hooks), none: in order (solver::advance)
    StageDriver* driver = nullptr;
    // clusters coupling lag: its lagged stages (advance_lagged), none: the level's step as is
    LagSteps<dimension>* lag = nullptr;
    // per cluster: 1 if the finer level reads it (Simulator::coupled), for the driver
    std::vector<std::uint8_t> const* coupled = nullptr;

    MKN_KUL_FN_SIG_RET std::size_t number() const { return ln; }
    // bumped when the level's geometry is rebuilt (what is kept per decomposition)
    MKN_KUL_FN_SIG_RET std::uint64_t generation() const;
    MKN_KUL_FN_SIG_RET auto& data();
    MKN_KUL_FN_SIG_RET auto mesh_size() const;

    // the level restricted to patches (local indices): every sets object holding one of them
    //  held by them alone (sets per cluster: doc/simulator/clusters.md), else throws
    MKN_KUL_FN_SIG_RET HybridLevel cluster_of(std::vector<std::size_t> const& patches);
    // its patches (the cluster's), and the i-th's index in the level
    MKN_KUL_FN_SIG_RET std::size_t size();
    MKN_KUL_FN_SIG_RET std::size_t at(std::size_t const i) const { return only ? (*only)[i] : i; }

    // fn(patch) for every local patch (the cluster's)
    void per_patch(auto&& fn);
    // fn touching only its patch, never python: on damn's pools; serial while scope timing
    //  (phlop's timer wants one thread a rank): doc/simulator/simulator.md. stage: its name in
    //  the work timeline
    void per_patch_threaded(auto&& fn, std::string_view stage = {});
    // per_patch_threaded(fn), then copy(how, what) (a resource key or a particle route), the copy
    //  in flight while the patches run in the work mode distance_first_overlaps (per patch movers,
    //  ranks and pools; else one after the other): doc/simulator/work_mode.md
    void per_patch_then_copy(auto&& fn, auto how, auto const& what, std::string_view stage = {});
    // work done over the level (cluster) at once: seconds[i] its patch i's, into the busy time if
    //  timed
    void busy(std::span<double const> seconds);
    MKN_KUL_FN_SIG_RET bool timing() const { return log.timing; }

    void copy(auto how, std::string const& key);
    void copy(auto how, amr::ParticleRoute auto const& copies);
    // the copy of a key's resources or of a particle route held over the step's stages
    //  (hierarchy/held_copy.hpp), on lane
    MKN_KUL_FN_SIG_RET std::unique_ptr<damn::mpi::HeldCopy> held_copy(auto how, auto const& what,
                                                                      damn::mpi::Lane lane);
    // patch ghosts, then level ghosts from the coarser level at t (B divergence free there)
    void fill_magnetic_ghosts(std::string const& key, double t);
    void fill_electric_ghosts(std::string const& key, double t);
    // a refined level's ion charge density and flux on its level ghosts (Ohm reads them one node
    //  beyond the level: its level ghost particles' deposits do not complete that node), from the
    //  coarser level at t, or (no t) from the coarser level's current ones; over an MHD level
    //  from its primitives (mhd_moment_ghosts.hpp) the same way
    void fill_moment_level_ghosts(double t);
    void fill_moment_level_ghosts();
    MKN_KUL_FN_SIG_RET double alpha(double t) const;
    void check_set(std::string const& key, std::string const& where);
    // the patches the copies fill (a subgraph's destinations: clusters coupling lag), none: all
    std::vector<std::size_t> const* filled = nullptr;
    void sums(char const* stage, double t); // -DDAMN_SUPER_DEBUG only

    // with the coarser level (ln > 0)
    MKN_KUL_FN_SIG_RET HybridLevel coarser() const
    {
        return {hierarchy, models, log, ln - 1, work_mode, timeline};
    }
    MKN_KUL_FN_SIG_RET double coarse_dt() const { return hierarchy.levels[ln].coarse_dt; }
    MKN_KUL_FN_SIG_RET int time_ratio() const
    {
        return damn::amr::cartesian::time_ratio(hierarchy, ln);
    }
    // its last step's share of its coarser level's step (flux sums' weight)
    MKN_KUL_FN_SIG_RET double substep_weight() const { return hierarchy.levels[ln].substep_weight; }
    void refine(auto const& op, damn::amr::LevelRegion region,
                std::vector<damn::amr::LevelPair> const& pairs, double alpha = 0);
    void refine(auto const& op, damn::amr::LevelRegion region,
                amr::ParticleRoute auto const& refines);
    void coarsen(auto const& op, std::vector<damn::amr::LevelPair> const& pairs);

private:
    using Clock = WorkTimeline::Clock;

    // copies are the level's: throws on a cluster
    // throws in a cluster (only); the level's transfer as a timeline phase
    MKN_KUL_FN_SIG_RET TimelinePhase whole_(char const* what) const;
    // hierarchy::fill_ghosts, its copy and level ghosts' refine timeline phases each
    void fill_ghosts_(std::string const& key, double t, auto&& pairs_of);
    void fill_moment_level_ghosts_(std::vector<damn::amr::LevelPair> const& pairs, double alpha);
    void fill_moment_level_ghosts_over_mhd_(double alpha);

    // run(task) on the pools, task(i) timed while timing (into the busy time) or a timeline is
    //  on: task(i) runs fn on patch i. Its spans kept in spans_() until the next call
    void timed_patches_(auto&& fn, auto&& run);
    // the first of each of chunk_tasks runs of the n patches (the last n), a patch a run if 0
    MKN_KUL_FN_SIG_RET std::vector<std::size_t> chunk_bounds_(std::size_t n);
    // fn on the pools (true), else per_patch(fn) (false)
    bool threaded_(auto&& fn);
    // the last timed_patches_'s spans into the timeline, if on
    void record_(std::string_view stage, std::string_view mode, Clock::time_point begin,
                 Clock::time_point work_end, Clock::time_point end);
    MKN_KUL_FN_SIG_RET static std::vector<WorkTimeline::Span>& spans_();
};



template<auto opts>
std::uint64_t HybridLevel<opts>::generation() const
{
    return hierarchy.levels[ln].generation;
}

template<auto opts>
auto& HybridLevel<opts>::data()
{
    return models.hybrid.levels[static_cast<int>(ln)];
}

template<auto opts>
auto HybridLevel<opts>::mesh_size() const
{
    return damn::amr::mesh_size(hierarchy.boxes, static_cast<int>(ln));
}

template<auto opts>
auto HybridLevel<opts>::cluster_of(std::vector<std::size_t> const& patches) -> HybridLevel
{
    auto& ld = data();
    std::vector<void const*> sets; // the cluster's (few: one per cluster with its own sets)
    std::vector<char> in(ld.data.size(), 0);
    for (auto const i : patches)
    {
        in.at(i) = 1;
        if (auto const* s = ld.data[i]->binding_.sets.get();
            std::ranges::find(sets, s) == sets.end())
            sets.push_back(s);
    }
    auto level = *this;
    for (std::size_t i = 0; i < ld.data.size(); ++i)
        if (!in[i] and std::ranges::find(sets, ld.data[i]->binding_.sets.get()) != sets.end())
            level.shares_sets = true;
    level.only = &patches;
    return level;
}

template<auto opts>
std::size_t HybridLevel<opts>::size()
{
    return only ? only->size() : data().data.size();
}

template<auto opts>
TimelinePhase HybridLevel<opts>::whole_(char const* const what) const
{
    if (only)
        throw std::logic_error(std::string{"plamn HybridLevel: "} + what
                               + " is the level's, not a cluster's");
    return TimelinePhase{timeline, ln, "transfer", what};
}

template<auto opts>
void HybridLevel<opts>::per_patch(auto&& fn)
{
    auto& ld     = data();
    auto const n = size();
    if (!log.timing)
    {
        for (std::size_t k = 0; k < n; ++k)
            fn(*ld.data[at(k)]);
        return;
    }
    for (std::size_t k = 0; k < n; ++k)
    {
        auto const i  = at(k);
        auto const t0 = std::chrono::steady_clock::now();
        fn(*ld.data[i]);
        log.busy_of(ln, ld.patches[i].box)
            += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
}

template<auto opts>
void HybridLevel<opts>::per_patch_threaded(auto&& fn, std::string_view const stage)
{
    auto const begin = Clock::now();
    if (!threaded_(fn))
        return;
    auto const end = Clock::now();
    record_(stage, "work", begin, end, end);
}

template<auto opts>
bool HybridLevel<opts>::threaded_(auto&& fn)
{
    using Pool    = damn::core::ThreadPool;
    using Patch_t = HybridModel<opts>::Patch_t;
    auto const n  = size();
    if constexpr (!Patch_t::per_patch_mover)
    {
        per_patch(fn);
        return false;
    }
    if (executor)
    {
        if (detail::in_task or n < 2)
        {
            per_patch(fn);
            return false;
        }
        auto const bounds = chunk_bounds_(n);
        timed_patches_(fn, [&](auto const& task) {
            std::optional<TimelinePhase> submitting{std::in_place, timeline, ln, "submit",
                                                    "patches"};
            damn::core::TaskGraph graph;
            for (std::size_t c = 0; c + 1 < bounds.size(); ++c)
                graph.add(
                    [&task, from = bounds[c], to = bounds[c + 1]] {
                        detail::TaskScope const in{};
                        for (auto i = from; i < to; ++i)
                            task(i);
                    },
                    {.group = group});
            auto const run = executor->submit(std::move(graph));
            submitting.reset();
            executor->wait(run);
        });
        return true;
    }
    if (Pool::n_pools < 2 or n < 2 or damn::mpi::scope_timing_active())
    {
        per_patch(fn);
        return false;
    }
    timed_patches_(fn, [&](auto const& task) {
        Pool::INSTANCE().patch_exec(n, [](std::size_t const i) { return i; }, task);
    });
    return true;
}

template<auto opts>
void HybridLevel<opts>::per_patch_then_copy(auto&& fn, auto const how, auto const& what,
                                            std::string_view const stage)
{
    using Pool       = damn::core::ThreadPool;
    using Patch_t    = HybridModel<opts>::Patch_t;
    auto const in    = whole_("per_patch_then_copy");
    auto const n     = data().data.size();
    auto const begin = Clock::now();
    if constexpr (Patch_t::per_patch_mover)
        if (work_mode and work_mode->mode == WorkMode::distance_first_overlaps and hierarchy.mpi()
            and Pool::n_pools > 1 and n > 1 and !damn::mpi::scope_timing_active())
        {
            Clock::time_point work_end;
            hierarchy::with_copy(
                models, ln, how, what, [&](auto const& pairs, auto const& access, auto& ld) {
                    damn::mpi::Copy c{how, hierarchy.levels[ln].links.neighbours, pairs, ld,
                                      access};
                    timed_patches_(fn, [&](auto const& task) {
                        Pool::INSTANCE().patch_exec(
                            n, [](std::size_t const i) { return i; }, task,
                            Pool::PatchHooks{.order   = c.remote_first(),
                                             .on_done = [&](std::size_t const i) { c.done(i); },
                                             .idle    = [&] { c.poll(); }});
                    });
                    work_end = Clock::now();
                    c.finish();
                });
            record_(stage, "distance_first_overlaps", begin, work_end, Clock::now());
            return;
        }
    bool const threaded = threaded_(fn);
    auto const work_end = Clock::now();
    hierarchy::copy(hierarchy, models, ln, how, what);
    if (threaded)
        record_(stage, "whole_patch", begin, work_end, Clock::now());
}

template<auto opts>
void HybridLevel<opts>::timed_patches_(auto&& fn, auto&& run)
{
    auto& ld         = data();
    auto& spans      = spans_(); // pool threads write their patches' own
    bool const timed = log.timing or (timeline and timeline->on());
    spans.assign(timed ? size() : 0, WorkTimeline::Span{});
    run([&](std::size_t const k) {
        if (spans.empty())
        {
            fn(*ld.data[at(k)]);
            return;
        }
        auto& span  = spans[k];
        span.thread = timeline_thread();
        span.t0     = Clock::now();
        fn(*ld.data[at(k)]);
        span.t1 = Clock::now();
    });
    if (log.timing)
        for (auto const k : mkn::kul::range(spans.size()))
            log.busy_of(ln, ld.patches[at(k)].box)
                += std::chrono::duration<double>(spans[k].t1 - spans[k].t0).count();
}

template<auto opts>
void HybridLevel<opts>::record_(std::string_view const stage, std::string_view const mode,
                                Clock::time_point const begin, Clock::time_point const work_end,
                                Clock::time_point const end)
{
    using Pool = damn::core::ThreadPool;
    if (!timeline or !timeline->on())
        return;
    auto& ld = data();
    static thread_local std::vector<std::size_t> cells;
    cells.clear();
    for (std::size_t k = 0; k < size(); ++k)
        cells.push_back(ld.patches[at(k)].box.size());
    timeline->threads = Pool::n_pools * Pool::threads_per_pool;
    timeline->record(ln, stage, mode, begin, work_end, end, spans_(), cells);
}

template<auto opts>
std::vector<WorkTimeline::Span>& HybridLevel<opts>::spans_()
{
    static thread_local std::vector<WorkTimeline::Span> spans; // the calling thread's
    return spans;
}

template<auto opts>
std::vector<std::size_t> HybridLevel<opts>::chunk_bounds_(std::size_t const n)
{
    std::vector<std::size_t> bounds{0};
    if (chunk_tasks == 0 or chunk_tasks >= n)
    {
        for (std::size_t k = 1; k <= n; ++k)
            bounds.push_back(k);
        return bounds;
    }
    auto& ld = data();
    std::vector<double> weight(n);
    for (std::size_t k = 0; k < n; ++k)
    {
        auto const i = at(k);
        weight[k]    = static_cast<double>(ld.patches[i].box.size());
        for (auto const& pop : ld.data[i]->ions)
            weight[k] += static_cast<double>(pop.domainParticles().size());
    }
    double const target
        = std::accumulate(weight.begin(), weight.end(), 0.0) / static_cast<double>(chunk_tasks);
    double w = 0;
    for (std::size_t k = 0; k < n; ++k)
    {
        w += weight[k];
        if (w >= target * static_cast<double>(bounds.size()) and k + 1 < n)
            bounds.push_back(k + 1);
    }
    bounds.push_back(n);
    return bounds;
}

template<auto opts>
void HybridLevel<opts>::busy(std::span<double const> const seconds)
{
    if (!log.timing)
        return;
    auto& ld = data();
    for (std::size_t k = 0; k < seconds.size(); ++k)
        log.busy_of(ln, ld.patches[at(k)].box) += seconds[k];
}

template<auto opts>
void HybridLevel<opts>::copy(auto const how, std::string const& key)
{
    auto const in = whole_("copy");
    hierarchy::copy(hierarchy, models, ln, how, key);
}

template<auto opts>
void HybridLevel<opts>::copy(auto const how, amr::ParticleRoute auto const& copies)
{
    auto const in = whole_("copy");
    hierarchy::copy(hierarchy, models, ln, how, copies);
}

template<auto opts>
auto HybridLevel<opts>::held_copy(auto const how, auto const& what, damn::mpi::Lane const lane)
    -> std::unique_ptr<damn::mpi::HeldCopy>
{
    auto const in = whole_("held_copy");
    return hierarchy::held_copy(hierarchy, models, ln, how, what, lane);
}

template<auto opts>
void HybridLevel<opts>::fill_magnetic_ghosts(std::string const& key, double const t)
{
    auto const in = whole_("fill_magnetic_ghosts");
    fill_ghosts_(key, t, [&] { return amr::kept_vector_pairs("EM_B_old", key, "EM_B"); });
    if (ln > 0)
    {
        TimelinePhase const touch{timeline, ln, "transfer", "touch_up_level_ghosts"};
        hierarchy::touch_up_level_ghosts(hierarchy, models, ln, key);
    }
    check_set(key, "magnetic ghosts");
}

template<auto opts>
void HybridLevel<opts>::fill_electric_ghosts(std::string const& key, double const t)
{
    auto const in = whole_("fill_electric_ghosts");
    fill_ghosts_(key, t, [&] { return amr::kept_vector_pairs("EM_E_old", key, "EM_E"); });
    check_set(key, "electric ghosts");
}

template<auto opts>
void HybridLevel<opts>::fill_moment_level_ghosts(double const t)
{
    static auto const pairs = [] { // the same every step: built once (read only after)
        auto out
            = amr::vector_pairs("ions_charge_flux_old", "ions_charge_flux", "ions_charge_flux");
        out.push_back({"ions_charge_density_old", "ions_charge_density", "ions_charge_density"});
        return out;
    }();
    if (ln > 0 and models.is_mhd(ln - 1))
        return fill_moment_level_ghosts_over_mhd_(alpha(t));
    if (ln > 0)
        fill_moment_level_ghosts_(pairs, damn::amr::cartesian::alpha(hierarchy, ln, t));
}

template<auto opts>
void HybridLevel<opts>::fill_moment_level_ghosts()
{
    static auto const pairs = [] {
        auto out = amr::vector_pairs("ions_charge_flux", "ions_charge_flux");
        out.push_back({"ions_charge_density", "ions_charge_density", ""});
        return out;
    }();
    if (ln > 0 and models.is_mhd(ln - 1))
        return fill_moment_level_ghosts_over_mhd_(1); // its primitives' latest
    fill_moment_level_ghosts_(pairs, 0);
}

template<auto opts>
void HybridLevel<opts>::fill_moment_level_ghosts_(std::vector<damn::amr::LevelPair> const& pairs,
                                                  double const alpha)
{
    if (ln == 0 or models.is_mhd(ln - 1))
        return;
    auto const in = whole_("fill_moment_level_ghosts");
    TimelinePhase const refine{timeline, ln, "transfer", "level_ghost_refine"};
    hierarchy::refine(hierarchy, models, ln, amr::FieldRefiner{},
                      damn::amr::LevelRegion::LevelGhosts, pairs, alpha);
}

template<auto opts>
void HybridLevel<opts>::fill_moment_level_ghosts_over_mhd_(double const alpha)
{
    using Patch_t     = HybridModel<opts>::Patch_t;
    auto constexpr gw = static_cast<int>(Patch_t::field_ghost_width);
    auto const in     = whole_("fill_moment_level_ghosts");
    TimelinePhase const fill{timeline, ln, "transfer", "level_ghost_refine"};
    auto const lni    = static_cast<int>(ln);
    auto const& boxes = hierarchy.boxes;
    auto const domain = damn::amr::level_domain(boxes, lni);
    auto& ld          = data();
    if (damn::amr::size(ld) == 0 or !ld.data[0]->over_mhd_old)
        return;
    static auto const reads = [] {
        std::vector<std::string> out;
        for (std::size_t i = 0; i < models::hybrid::mhd_prim_old_names.size(); ++i)
            out.emplace_back(models::hybrid::mhd_prim_names[i]); // P not read
        for (auto const* name : models::hybrid::mhd_prim_old_names)
            out.emplace_back(name);
        return out;
    }();
    static auto const fills
        = std::vector<std::string>(mhd_ghost_moment_names.begin(), mhd_ghost_moment_names.end());
    damn::amr::Leases leases; // tiled fields: on untiled temporaries
    leases.add(ld, fills, damn::amr::Lease::fill);
    leases.add(ld, reads, damn::amr::Lease::read);
    per_patch([&](auto& patch) {
        auto ghosts = patch.layout.cells;
        for (std::size_t d = 0; d < dimension; ++d)
            ghosts.lower[d] -= gw, ghosts.upper[d] += gw;
        moments_from_mhd(patch, damn::amr::covered_by_level(boxes, lni, ghosts), domain,
                         boxes.periodic, alpha);
    });
}

template<auto opts>
void HybridLevel<opts>::fill_ghosts_(std::string const& key, double const t, auto&& pairs_of)
{
    {
        TimelinePhase const copy{timeline, ln, "transfer", "ghost_copy"};
        hierarchy::copy(hierarchy, models, ln, damn::amr::fill_ghosts, key);
    }
    if (ln > 0)
    {
        TimelinePhase const refine{timeline, ln, "transfer", "level_ghost_refine"};
        hierarchy::refine(hierarchy, models, ln, amr::FieldRefiner{},
                          damn::amr::LevelRegion::LevelGhosts, pairs_of(),
                          damn::amr::cartesian::alpha(hierarchy, ln, t));
    }
}

template<auto opts>
double HybridLevel<opts>::alpha(double const t) const
{
    return damn::amr::cartesian::alpha(hierarchy, ln, t);
}

template<auto opts>
void HybridLevel<opts>::check_set(std::string const& key, std::string const& where)
{
    if constexpr (DAMN_DEBUG)
        damn::amr::check_set(hierarchy.boxes, data(), ln, {key + "_x", key + "_y", key + "_z"},
                             where, filled);
}

template<auto opts>
void HybridLevel<opts>::sums(char const* const stage, double const t)
{
    hierarchy::sums(hierarchy, models, ln, stage, t);
}

template<auto opts>
void HybridLevel<opts>::refine(auto const& op, damn::amr::LevelRegion const region,
                               std::vector<damn::amr::LevelPair> const& pairs, double const alpha)
{
    auto const in = whole_("refine");
    hierarchy::refine(hierarchy, models, ln, op, region, pairs, alpha);
}

template<auto opts>
void HybridLevel<opts>::refine(auto const& op, damn::amr::LevelRegion const region,
                               amr::ParticleRoute auto const& refines)
{
    auto const in = whole_("refine");
    hierarchy::refine(hierarchy, models, ln, op, region, refines);
}

template<auto opts>
void HybridLevel<opts>::coarsen(auto const& op, std::vector<damn::amr::LevelPair> const& pairs)
{
    auto const in = whole_("coarsen");
    hierarchy::coarsen(hierarchy, models, ln, op, pairs);
}
} // namespace plamn::solver::hybrid

#endif // PLAMN_SOLVER_HYBRID_LEVEL_HPP
