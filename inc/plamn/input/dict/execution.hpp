#ifndef PLAMN_INPUT_DICT_EXECUTION_HPP
#define PLAMN_INPUT_DICT_EXECUTION_HPP

#include "plamn/core/tuning.hpp"

#include "plamn/solver/work_mode.hpp"

#include "plamn/input/def.hpp"
#include "plamn/input/dict/reader.hpp"
#include "plamn/input/execution.hpp"

#include "damn/core/data/clusters.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

// how the simulation runs from simulation/{threading, tiling, clusters, work_mode, tuning}
//  (input/dict/reader.hpp); plamn's Python writes them (plamn/tiling.py, clusters.py,
//  work_mode.py, tuning.py)
namespace plamn::input::dict
{
// tiling (mode, then a tree per mode): every mode given read, the mode active; none: damn's
//  default_tiling(); a tree without its mode refused
damn::core::TilingSpec tiling(Reader& r);

// clusters (mode, then a tree per mode that has params): every mode given read, the mode active;
//  none: a patch each; a tree without its mode refused
damn::core::ClustersSpec clusters(Reader& r);

// threading/{pools, threads_per_pool}, default 1; work_mode: its mode (none: whole_patch), clusters
//  (cluster_steps), groups and timeline; tuning/{over_alloc, chunk_border, stream_threads,
//  gpu_tile_deposit, gpu_warp_cell_min_ppc, settle_threads}, each none: core::Tuning's
Execution execution(Reader& r);

} // namespace plamn::input::dict


namespace plamn::input::dict::detail
{
// a per axis value: 1 to 3 of them, the rest the last given
std::array<std::size_t, 3> per_axis(std::vector<int> const& values, std::string const& key);

// a count at path, 0 or above; otherwise if missing
std::size_t count(Reader& r, std::string const& path, int otherwise = 0);
// count, the path required
std::size_t need_count(Reader& r, std::string const& path);

} // namespace plamn::input::dict::detail


namespace plamn::input::dict
{

inline damn::core::TilingSpec tiling(Reader& r)
{
    using namespace damn::core;
    using enum TilingMode;
    std::string const t = simulation + "tiling/";
    auto const mode     = r.maybe<std::string>(t + "mode");
    if (!mode)
    {
        if (r.find(simulation + "tiling"))
            input::detail::fail(t + "mode: required with a tiling tree");
        return default_tiling();
    }
    TilingSpec spec;
    std::string const g = t + "greedy/";
    if (r.find(g + "min_tile_size"))
        spec.set<greedy>(
            {.min_tile_size = detail::count(r, g + "min_tile_size"),
             .max_tile_size = detail::need_count(r, g + "max_tile_size"),
             .min_patch_size_before_split
             = detail::need_count(r, g + "min_patch_size_before_split"),
             .greedy_axis = TilingOptions::axes_of(r.need<std::string>(g + "greedy_axis"))});
    if (auto const max = r.maybe<std::vector<int>>(t + "fit/max_tile_size"))
        spec.set<fit>({detail::per_axis(*max, t + "fit/max_tile_size")});
    if (auto const counts = r.maybe<std::vector<int>>(t + "count/counts"))
        spec.set<count>({detail::per_axis(*counts, t + "count/counts")});
    spec.select(*mode);
    return spec;
}

inline damn::core::ClustersSpec clusters(Reader& r)
{
    using enum damn::core::ClustersMode;
    std::string const c           = simulation + "clusters/";
    damn::core::ClustersSpec spec = damn::core::ClustersSpec::of<patch>();
    auto const mode               = r.maybe<std::string>(c + "mode");
    if (!mode)
    {
        if (r.find(simulation + "clusters"))
            input::detail::fail(c + "mode: required with a clusters tree");
        return spec;
    }
    spec.set<all>();
    damn::core::ClustersCoupling coupled;
    coupled.margin = r.maybe<int>(c + "coupling/margin").value_or(coupled.margin);
    coupled.lag    = detail::count(r, c + "coupling/lag");
    coupled.retune = detail::count(r, c + "coupling/retune");
    spec.set<damn::core::ClustersMode::coupling>(coupled);
    if (auto const cells = r.maybe<int>(c + "blocks/cells"))
    {
        if (*cells < 1)
            input::detail::fail(c + "blocks/cells above 0");
        spec.set<blocks>({.cells = static_cast<std::size_t>(*cells)});
    }
    spec.select(*mode);
    return spec;
}

inline Execution execution(Reader& r)
{
    using enum solver::WorkMode;
    Execution e;
    std::string const th         = simulation + "threading/";
    e.threading.pools            = detail::count(r, th + "pools", 1);
    e.threading.threads_per_pool = detail::count(r, th + "threads_per_pool", 1);
    e.tiling                     = tiling(r);
    e.clusters                   = clusters(r);

    std::string const w = simulation + "work_mode/";
    if (auto const mode = r.maybe<std::string>(w + "mode"))
    {
        e.work_mode.set<distance_first_overlaps>();
        e.work_mode.select(*mode);
    }
    e.cluster_steps      = r.maybe<int>(w + "clusters").value_or(0) != 0;
    e.timeline           = r.maybe<std::string>(w + "timeline").value_or("");
    std::string const g  = w + "groups/";
    std::string const tu = simulation + "tuning/";
    e.tuning.over_alloc  = r.maybe<double>(tu + "over_alloc");
    e.tuning.chunk_border
        = r.maybe<double>(tu + "chunk_border").value_or(core::Tuning{}.chunk_border);
    e.tuning.stream_threads        = detail::count(r, tu + "stream_threads", 1);
    e.tuning.gpu_tile_deposit      = r.maybe<std::string>(tu + "gpu_tile_deposit").value_or("");
    e.tuning.gpu_warp_cell_min_ppc = detail::count(
        r, tu + "gpu_warp_cell_min_ppc", static_cast<int>(core::Tuning{}.gpu_warp_cell_min_ppc));
    if (r.maybe<int>(tu + "settle_threads"))
        e.tuning.settle_threads = detail::count(r, tu + "settle_threads");
    e.groups = {.finer         = detail::count(r, g + "finer"),
                .coarse        = detail::count(r, g + "coarse"),
                .steal         = r.maybe<int>(g + "steal").value_or(1) != 0,
                .quantum       = detail::count(r, g + "quantum"),
                .segments      = detail::count(r, g + "segments"),
                .finer_chunks  = detail::count(r, g + "chunks/finer"),
                .coarse_chunks = detail::count(r, g + "chunks/coarse")};
    return e;
}

} // namespace plamn::input::dict


namespace plamn::input::dict::detail
{

inline std::array<std::size_t, 3> per_axis(std::vector<int> const& values, std::string const& key)
{
    if (values.empty() or values.size() > 3)
        input::detail::fail(key + ": 1 to 3 values");
    std::array<std::size_t, 3> out{};
    for (std::size_t d = 0; d < 3; ++d)
    {
        auto const v = values[std::min(d, values.size() - 1)];
        if (v < 1)
            input::detail::fail(key + ": values above 0");
        out[d] = static_cast<std::size_t>(v);
    }
    return out;
}

inline std::size_t count(Reader& r, std::string const& path, int const otherwise)
{
    auto const v = r.maybe<int>(path).value_or(otherwise);
    if (v < 0)
        input::detail::fail(path + " " + std::to_string(v) + ": 0 or above");
    return static_cast<std::size_t>(v);
}

inline std::size_t need_count(Reader& r, std::string const& path)
{
    r.need<int>(path);
    return count(r, path);
}

} // namespace plamn::input::dict::detail

#endif /* PLAMN_INPUT_DICT_EXECUTION_HPP */
