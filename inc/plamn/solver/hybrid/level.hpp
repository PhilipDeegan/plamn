#ifndef PLAMN_SOLVER_HYBRID_LEVEL_HPP
#define PLAMN_SOLVER_HYBRID_LEVEL_HPP

// what the hybrid model's solvers use of a level: its data, its patches' work (busy time into the
//  decomposition log while timed), its transfers and ghost fills over the hierarchy

// IWYU pragma: no_forward_declare plamn::hierarchy::Hierarchy
// IWYU pragma: no_forward_declare damn::amr::LevelRegion
// IWYU pragma: no_forward_declare damn::amr::LevelPair
// IWYU pragma: no_forward_declare plamn::load_balancer::DecompositionLog
// IWYU pragma: no_forward_declare plamn::solver::Models

#include "plamn/amr/level_pairs.hpp"
#include "plamn/amr/particle_access.hpp"

#include "plamn/hierarchy/ghosts.hpp"
#include "plamn/hierarchy/hierarchy.hpp"
#include "plamn/hierarchy/sums.hpp"
#include "plamn/hierarchy/transfers.hpp"

#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/models.hpp"
#include "plamn/solver/work_mode.hpp"

#include "plamn/load_balancer/decomposition_log.hpp"

#include "damn/amr/hierarchy.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/mpi/copy.hpp"
#include "damn/mpi/scope_timing.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/range.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <string>
#include <vector>

namespace plamn::solver::hybrid
{
template<auto opts>
struct HybridLevel
{
    static constexpr std::size_t dimension = opts.dimension;

    hierarchy::Hierarchy<dimension>& hierarchy;
    Models<opts>& models;
    load_balancer::DecompositionLog<dimension>& log;
    std::size_t ln;
    WorkModeSpec const* work_mode = nullptr; // none: whole_patch

    MKN_KUL_FN_SIG_RET std::size_t number() const { return ln; }
    // bumped when the level's geometry is rebuilt (what is kept per decomposition)
    MKN_KUL_FN_SIG_RET std::uint64_t generation() const;
    MKN_KUL_FN_SIG_RET auto& data();
    MKN_KUL_FN_SIG_RET auto mesh_size() const;

    // fn(patch) for every local patch
    void per_patch(auto&& fn);
    // fn touching only its patch, never python: on damn's pools; serial while scope timing
    //  (phlop's timer wants one thread a rank): doc/simulator/simulator.md
    void per_patch_threaded(auto&& fn);
    // per_patch_threaded(fn), then copy(how, what) (a resource key or a particle route), the copy
    //  in flight while the patches run in the work mode distance_first_overlaps (per patch movers,
    //  ranks and pools; else one after the other): doc/simulator/work_mode.md
    void per_patch_then_copy(auto&& fn, auto how, auto const& what);
    // work done over the level at once: seconds[i] patch i's, into the busy time if timed
    void busy(std::span<double const> seconds);
    MKN_KUL_FN_SIG_RET bool timing() const { return log.timing; }

    void copy(auto how, std::string const& key);
    void copy(auto how, amr::ParticleRoute auto const& copies);
    // patch ghosts, then level ghosts from the coarser level at t (B divergence free there)
    void fill_magnetic_ghosts(std::string const& key, double t);
    void fill_electric_ghosts(std::string const& key, double t);
    MKN_KUL_FN_SIG_RET double alpha(double t) const;
    void check_set(std::string const& key, std::string const& where);
    void sums(char const* stage, double t); // -DDAMN_SUPER_DEBUG only

    // with the coarser level (ln > 0)
    MKN_KUL_FN_SIG_RET HybridLevel coarser() const
    {
        return {hierarchy, models, log, ln - 1, work_mode};
    }
    MKN_KUL_FN_SIG_RET double coarse_dt() const { return hierarchy.levels[ln].coarse_dt; }
    MKN_KUL_FN_SIG_RET int time_ratio() const { return hierarchy::time_ratio(hierarchy); }
    // its last step's share of its coarser level's step (flux sums' weight)
    MKN_KUL_FN_SIG_RET double substep_weight() const { return hierarchy.levels[ln].substep_weight; }
    void refine(auto const& op, damn::amr::LevelRegion region,
                std::vector<damn::amr::LevelPair> const& pairs, double alpha = 0);
    void refine(auto const& op, damn::amr::LevelRegion region,
                amr::ParticleRoute auto const& refines);
    void coarsen(auto const& op, std::vector<damn::amr::LevelPair> const& pairs);

private:
    // run(task) on the pools, task(i) timed into the busy time while timing: task(i) runs fn on
    //  patch i
    void timed_patches_(auto&& fn, auto&& run);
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
void HybridLevel<opts>::per_patch(auto&& fn)
{
    auto& ld = data();
    if (!log.timing)
    {
        for (auto& patch : ld.data)
            fn(*patch);
        return;
    }
    for (std::size_t i = 0; i < ld.data.size(); ++i)
    {
        auto const t0 = std::chrono::steady_clock::now();
        fn(*ld.data[i]);
        log.busy_of(ln, ld.patches[i].box)
            += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
}

template<auto opts>
void HybridLevel<opts>::per_patch_threaded(auto&& fn)
{
    using Pool    = damn::core::ThreadPool;
    using Patch_t = HybridModel<opts>::Patch_t;
    auto& ld      = data();
    auto const n  = ld.data.size();
    if constexpr (!Patch_t::per_patch_mover)
        return per_patch(fn);
    if (Pool::n_pools < 2 or n < 2 or damn::mpi::scope_timing_active())
        return per_patch(fn);
    timed_patches_(fn, [&](auto const& task) {
        Pool::INSTANCE().patch_exec(n, [](std::size_t const i) { return i; }, task);
    });
}

template<auto opts>
void HybridLevel<opts>::per_patch_then_copy(auto&& fn, auto const how, auto const& what)
{
    using Pool    = damn::core::ThreadPool;
    using Patch_t = HybridModel<opts>::Patch_t;
    auto const n  = data().data.size();
    if constexpr (Patch_t::per_patch_mover)
        if (work_mode and work_mode->holds<WorkMode::distance_first_overlaps>() and hierarchy.mpi()
            and Pool::n_pools > 1 and n > 1 and !damn::mpi::scope_timing_active())
        {
            hierarchy::with_copy(
                models, ln, how, what, [&](auto const& pairs, auto const& access, auto& ld) {
                    damn::mpi::Copy c{how, hierarchy.levels[ln].links.neighbours, pairs, access,
                                      ld};
                    timed_patches_(fn, [&](auto const& task) {
                        Pool::INSTANCE().patch_exec(
                            n, [](std::size_t const i) { return i; }, task,
                            Pool::PatchHooks{.order   = c.remote_first(),
                                             .on_done = [&](std::size_t const i) { c.done(i); },
                                             .idle    = [&] { c.poll(); }});
                    });
                    c.finish();
                });
            return;
        }
    per_patch_threaded(fn);
    hierarchy::copy(hierarchy, models, ln, how, what);
}

template<auto opts>
void HybridLevel<opts>::timed_patches_(auto&& fn, auto&& run)
{
    // the calling thread's, a cache line per patch: pool threads write their patches' own
    struct alignas(64) Busy
    {
        double seconds;
    };
    auto& ld = data();
    static thread_local std::vector<Busy> busy;
    busy.assign(log.timing ? ld.data.size() : 0, Busy{0.});
    run([&](std::size_t const i) {
        auto const t0 = std::chrono::steady_clock::now();
        fn(*ld.data[i]);
        if (!busy.empty())
            busy[i].seconds
                = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    });
    for (auto const i : mkn::kul::range(busy.size()))
        log.busy_of(ln, ld.patches[i].box) += busy[i].seconds;
}

template<auto opts>
void HybridLevel<opts>::busy(std::span<double const> const seconds)
{
    if (!log.timing)
        return;
    auto& ld = data();
    for (std::size_t i = 0; i < seconds.size(); ++i)
        log.busy_of(ln, ld.patches[i].box) += seconds[i];
}

template<auto opts>
void HybridLevel<opts>::copy(auto const how, std::string const& key)
{
    hierarchy::copy(hierarchy, models, ln, how, key);
}

template<auto opts>
void HybridLevel<opts>::copy(auto const how, amr::ParticleRoute auto const& copies)
{
    hierarchy::copy(hierarchy, models, ln, how, copies);
}

template<auto opts>
void HybridLevel<opts>::fill_magnetic_ghosts(std::string const& key, double const t)
{
    hierarchy::fill_ghosts(hierarchy, models, ln, key, t,
                           [&] { return amr::kept_vector_pairs("EM_B_old", key, "EM_B"); });
    if (ln > 0)
        hierarchy::touch_up_level_ghosts(hierarchy, models, ln, key);
    check_set(key, "magnetic ghosts");
}

template<auto opts>
void HybridLevel<opts>::fill_electric_ghosts(std::string const& key, double const t)
{
    hierarchy::fill_ghosts(hierarchy, models, ln, key, t,
                           [&] { return amr::kept_vector_pairs("EM_E_old", key, "EM_E"); });
    check_set(key, "electric ghosts");
}

template<auto opts>
double HybridLevel<opts>::alpha(double const t) const
{
    return hierarchy::alpha(hierarchy, ln, t);
}

template<auto opts>
void HybridLevel<opts>::check_set(std::string const& key, std::string const& where)
{
    hierarchy::check_set(hierarchy, data(), ln, key, where);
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
    hierarchy::refine(hierarchy, models, ln, op, region, pairs, alpha);
}

template<auto opts>
void HybridLevel<opts>::refine(auto const& op, damn::amr::LevelRegion const region,
                               amr::ParticleRoute auto const& refines)
{
    hierarchy::refine(hierarchy, models, ln, op, region, refines);
}

template<auto opts>
void HybridLevel<opts>::coarsen(auto const& op, std::vector<damn::amr::LevelPair> const& pairs)
{
    hierarchy::coarsen(hierarchy, models, ln, op, pairs);
}

} // namespace plamn::solver::hybrid

#endif // PLAMN_SOLVER_HYBRID_LEVEL_HPP
