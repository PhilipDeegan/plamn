#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_MULTI_BORIS_MKN_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_MULTI_BORIS_MKN_HPP

// mkn_xyz::MultiBoris: the mkn.gpu dispatch, a stream per patch:
//  doc/core/numerics/particles_synchronised_mover/moving/particles_moving.md

#include "plamn/core/data/electromag/electromag.hpp"
#include "plamn/core/data/field/field_tiles.hpp"
#include "plamn/core/data/grid/ghost_width_calculator.hpp"
#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/data/particles/storage/soa.hpp"
#include "plamn/core/data/tensorfield/tensorfield.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/numerics/interpolator/cell_gather.hpp"
#include "plamn/core/numerics/interpolator/interpolator.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/aos_moving.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/tiled_moving.hpp"
#include "plamn/core/numerics/pusher/boris.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/span.hpp"

#include "mkn/gpu.hpp"
#include "mkn/kul/env.hpp"
#include "mkn/kul/for.hpp"
#include "mkn/kul/meta.hpp"
#include "mkn/kul/span.hpp" // after damn: device functions (MKN_KUL_FN_SIG_ALL)
#include "mkn/kul/throw.hpp"

#if defined(MKN_WITH_MKN_AVX) // the AoS4SoAChunked staging
#include "plamn/core/data/particles/aos_transpose.hpp"
#endif

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core::mkn_xyz
{

// ── mkn.gpu dispatch: one ThreadedStreamLauncher host thread + stream per patch ────────
// same per patch steps/functors as core::MultiBoris, plus the GPU kernel paths

template<typename ModelAccessor, typename Interpolator>
struct MultiBoris : core::MultiBoris<ModelAccessor, Interpolator>
{
    using Super           = core::MultiBoris<ModelAccessor, Interpolator>;
    using Backend         = Super::Backend;
    using Particles_t     = Super::Particles_t;
    using Box_t           = damn::core::Box<int, Super::dim>;
    using StreamLauncher  = damn::core::gpu::ThreadedStreamLauncher<ModelAccessor>;
    using GpuBoxSpanSet_t = mkn::kul::SpanSet<Box_t, damn::core::default_span_size_t>;

    // damn's synchronous pools (DAMN_THREAD_POOL_SYNC): the host steps on this thread too
    static constexpr bool synchronous = damn::core::ThreadPool::synchronous;

    MultiBoris(double const dt_, ModelAccessor& _accessor)
        : Super{dt_, _accessor}
    {
    }

    template<MultiBorisMode mode = MultiBorisMode::REF>
    void move(auto const& boxings);

    // host threads for the per patch steps (PLAMN_STREAM_THREADS, default 1): none if synchronous
    static std::size_t stream_threads()
    {
        static std::size_t const n = mkn::kul::env::get_as<std::size_t>("PLAMN_STREAM_THREADS", 1);
        return synchronous ? 0 : std::max<std::size_t>(n, 1);
    }
    StreamLauncher streamer{this->accessor, stream_threads()};
    // built per push (prepare_gpu_copy), unless borrowed: the boxings' own (a level's kept
    //  LevelBoxings); nlgb what the push reads
    std::shared_ptr<GpuBoxSpanSet_t> gpu_nlgb;
    GpuBoxSpanSet_t const* nlgb = nullptr;
};


template<typename ModelAccessor, typename Interpolator>
template<MultiBorisMode mode>
void MultiBoris<ModelAccessor, Interpolator>::move(auto const& boxings)
{
    static constexpr auto copy     = mode == MultiBorisMode::COPY;
    static constexpr auto is_gpu   = Particles_t::alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
    static constexpr auto gpu_copy = copy and is_gpu and Backend::has_gpu_copy;

    if constexpr (gpu_copy)
    {
        if constexpr (requires { boxings.gpu_nlgb; })
        { // the level's, kept per decomposition: nothing built or allocated per push
            nlgb = boxings.gpu_nlgb.get();
        }
        else
            Backend::prepare_gpu_copy(*this, boxings);
    }

    auto move = [&](auto const i) mutable {
        if constexpr (gpu_copy)
            Backend::template move_gpu_copy<mode>(*this, i);
        else if constexpr (copy) // CPU, or GPU_UNIFIED without a GPU copy kernel (AoSPCTS)
        {
            if constexpr (is_gpu) // unified memory: wait for prior work on this patch
                streamer.streams[i].sync();
            Backend::template move_cpu_copy<mode>(*this, boxings, i);
        }
        else if constexpr (requires { Backend::flat; }) // untiled: needs the patch boxings
            Backend::template move_rest<mode>(*this, boxings, i);
        else
            Backend::template move_rest<mode>(*this, i);
    };
    auto sync = [&](auto const i) mutable {
        if constexpr (not copy)
        {
            if constexpr (is_gpu) // unified memory: wait for the patch's kernels
                streamer.streams[i].sync();
            auto view = this->accessor[i];
            Backend::sync_ref(view, streamer.streams[i]);
        }
    };

    if constexpr (synchronous)
    {
        for (std::size_t i = 0; i < this->accessor.size(); ++i)
        {
            move(i);
            sync(i);
        }
    }
    else
    {
        // .host() takes a forwarding reference: passing the named lvalues directly
        // would deduce a reference type and store a dangling ref to this stack frame
        // once move() returns, so move them in to get a real, owned copy instead
        streamer.host(std::move(move));
        streamer.host(std::move(sync));
    }
}

} // namespace plamn::core::mkn_xyz

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_MULTI_BORIS_MKN_HPP
