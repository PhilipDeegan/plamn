#ifndef PLAMN_SOLVER_HYBRID_LEVEL_BOXINGS_HPP
#define PLAMN_SOLVER_HYBRID_LEVEL_BOXINGS_HPP

// what a level's push needs of its decomposition, kept from one step to the next: every patch's
//  boxing by patch id (a PatchBoxings: .at(id)), and on unified memory the device list of their
//  non level ghost boxes (in the level accessor's patch order, read by the device copy push:
//  mkn_xyz::MultiBoris borrows it instead of building its own each push), and a cluster's in its
//  patches' order (of: a cluster's push). Rebuilt when the level's generation (a new
//  decomposition) differs from the one they were made for

#include "damn/core/geometry/box.hpp"
#include "damn/core/memory/allocators.hpp"

#include "mkn/gpu.hpp"

#if DAMN_HAVE_MKN_GPU
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/memory/span.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/span.hpp" // after damn: device functions (MKN_KUL_FN_SIG_ALL)
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <ranges>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace plamn::solver
{

template<typename Boxing_t>
struct LevelBoxingMap
{
    std::uint64_t generation = std::numeric_limits<std::uint64_t>::max(); // none yet
    std::unordered_map<std::string, Boxing_t> map;

    auto const& at(std::string const& id) const { return map.at(id); }

    // the accessor's patches' boxings (data: its level data, a patch's boxing at ->boxing)
    void rebuild_map(auto const& accessor, auto const& data)
    {
        map.clear();
        for (std::size_t i = 0; i < accessor.size(); ++i)
            map.try_emplace(accessor.id(i), *data.data[i]->boxing);
    }
};

template<typename Boxing_t, auto alloc_mode>
struct LevelBoxings : LevelBoxingMap<Boxing_t>
{
    void rebuild(std::uint64_t const generation, auto const& accessor, auto const& data)
    {
        this->rebuild_map(accessor, data);
        this->generation = generation;
    }
};

#if DAMN_HAVE_MKN_GPU
template<typename Boxing_t>
struct LevelBoxings<Boxing_t, damn::AllocatorMode::GPU_UNIFIED> : LevelBoxingMap<Boxing_t>
{
    using Box_t           = damn::core::Box<int, Boxing_t::Layout_t::dimension>;
    using GpuBoxSpanSet_t = mkn::kul::SpanSet<Box_t, damn::core::default_span_size_t>;

    // per patch, the accessor's order: spans over managed memory, passed to the kernels
    std::shared_ptr<GpuBoxSpanSet_t> gpu_nlgb;

    // a cluster's push's boxings: the level's by id, its patches' device list
    struct Cluster
    {
        LevelBoxings const* level;
        std::shared_ptr<GpuBoxSpanSet_t> gpu_nlgb;

        auto const& at(std::string const& id) const { return level->at(id); }
    };

    void rebuild(std::uint64_t const generation, auto const& accessor, auto const& data)
    {
        this->rebuild_map(accessor, data);
        gpu_nlgb = device_boxes_(accessor);
        clusters_.clear();
        this->generation = generation;
    }

    // accessor's (over a cluster's patches, LevelAccessor::only), made once a decomposition; from
    //  any thread (the executor's tasks, a chunk of patches each)
    MKN_KUL_FN_SIG_RET Cluster of(auto const& accessor)
    {
        static std::mutex mutex;
        std::scoped_lock const lock{mutex};
        auto const& patches = *accessor.only;
        auto it = std::ranges::find(clusters_, patches, &std::pair<Patches, Kept>::first);
        if (it == clusters_.end())
            it = clusters_.insert(clusters_.end(), {patches, device_boxes_(accessor)});
        return {this, it->second};
    }

private:
    using Patches = std::vector<std::size_t>;
    using Kept    = std::shared_ptr<GpuBoxSpanSet_t>;
    std::vector<std::pair<Patches, Kept>> clusters_; // a decomposition's clusters seen

    // the accessor's patches' non level ghost boxes, its order
    Kept device_boxes_(auto const& accessor) const
    {
        std::vector<damn::core::default_span_size_t> sizes;
        sizes.reserve(accessor.size());
        for (std::size_t i = 0; i < accessor.size(); ++i)
            sizes.push_back(this->at(accessor.id(i)).nonLevelGhostBox.size());
        std::vector<Box_t, mkn::gpu::ManagedAllocator<Box_t>> block;
        block.reserve(std::accumulate(sizes.begin(), sizes.end(), std::size_t{0}));
        for (std::size_t i = 0; i < accessor.size(); ++i)
        {
            auto const& boxes = this->at(accessor.id(i)).nonLevelGhostBox;
            block.insert(block.end(), boxes.begin(), boxes.end());
        }
        return mkn::kul::owned_span_set<Box_t, damn::core::default_span_size_t>(std::move(block),
                                                                                sizes);
    }
};
#endif

} // namespace plamn::solver

#endif /* PLAMN_SOLVER_HYBRID_LEVEL_BOXINGS_HPP */
