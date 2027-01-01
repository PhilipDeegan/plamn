#ifndef PLAMN_INPUT_EXECUTION_HPP
#define PLAMN_INPUT_EXECUTION_HPP

#include "plamn/core/tuning.hpp"

#include "plamn/solver/work_mode.hpp"

#include "plamn/input/def.hpp"

#include "damn/core/data/clusters.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"

#include "mkn/kul/dao.hpp"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <tuple>

// how the simulation runs, not what it computes (doc/input.md): threads, tiles, clusters, the work
//  mode
namespace plamn::input
{

// damn's thread pools: a pool works a patch, its threads the patch's tiles (Python's
//  Simulation(threading=ph.threading(...)): plamn/threads.py)
struct Threading
{
    std::size_t pools = 1, threads_per_pool = 1;

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"pools", self.pools},
                          dao::kv{"threads_per_pool", self.threads_per_pool}};
    }
};

// worker threads for the finer levels' patch work and for level 0's (each taking the other's
//  tasks when it has none, if steal), the main thread driving them; quantum: patches a task of
//  level 0's stages held back (clusters coupling lag). finer 0: none (the thread pools)
struct WorkGroups
{
    std::size_t finer = 0, coarse = 0;
    bool steal          = true;
    std::size_t quantum = 0; // 0: by particles, a few tasks a worker
    // level 0's held back stages' copies run after each finer step (Simulator::StepOps::advance),
    //  0: spread evenly over the finer steps
    std::size_t segments = 0;
    // tasks a worker of the finer levels' patch work and of level 0's, 0: a task a patch
    std::size_t finer_chunks = 0, coarse_chunks = 0;

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"finer", self.finer},
                          dao::kv{"coarse", self.coarse},
                          dao::kv{"steal", self.steal},
                          dao::kv{"quantum", self.quantum},
                          dao::kv{"segments", self.segments},
                          dao::kv{"finer_chunks", self.finer_chunks},
                          dao::kv{"coarse_chunks", self.coarse_chunks}};
    }
};

// cluster_steps: a hybrid level's step a cluster at a time (solver::hybrid::each_cluster), else
//  the level at once; timeline: where the hybrid levels' threaded work is timed, empty: off
struct Execution
{
    Threading threading{};
    damn::core::TilingSpec tiling = damn::core::default_tiling();
    damn::core::ClustersSpec clusters
        = damn::core::ClustersSpec::of<damn::core::ClustersMode::patch>();
    solver::WorkModeSpec work_mode = solver::WorkModeSpec::of<solver::WorkMode::whole_patch>();
    bool cluster_steps             = false;
    WorkGroups groups{};
    std::string timeline{};
    core::Tuning tuning{}; // the run's performance settings (process wide: core::tuning())

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{
            dao::kv{"threading", self.threading},         dao::kv{"tiling", self.tiling},
            dao::kv{"clusters", self.clusters},           dao::kv{"work_mode", self.work_mode},
            dao::kv{"cluster_steps", self.cluster_steps}, dao::kv{"groups", self.groups},
            dao::kv{"timeline", self.timeline},           dao::kv{"tuning", self.tuning}};
    }
};

// threads at least one a pool and a pool; the tiling's, clusters' and work mode's active DAO held
//  and valid
void check(Execution const& execution);

inline void check(Execution const& execution)
{
    if (execution.threading.pools < 1 or execution.threading.threads_per_pool < 1)
        detail::fail("execution: threading pools and threads_per_pool 1 or above");
    auto const valid = [](auto const& dao) { dao.validate(); };
    execution.tiling(valid);
    execution.clusters(valid);
    execution.work_mode(valid);
    auto const& t = execution.tuning;
    if (t.over_alloc and !(std::isfinite(*t.over_alloc) and *t.over_alloc >= 0))
        detail::fail("execution: tuning over_alloc finite, 0 or above");
    if (!(std::isfinite(t.chunk_border) and t.chunk_border >= 1))
        detail::fail("execution: tuning chunk_border finite, 1 or above");
    if (t.stream_threads < 1)
        detail::fail("execution: tuning stream_threads 1 or above");
    if (auto const& m = t.gpu_tile_deposit;
        !m.empty() and m != "shared_all" and m != "shared_one" and m != "global")
        detail::fail("execution: tuning gpu_tile_deposit shared_all, shared_one or global, not "
                     + m);
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_EXECUTION_HPP */
