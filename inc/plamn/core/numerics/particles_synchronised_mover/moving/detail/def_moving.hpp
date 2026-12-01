#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_DEF_MOVING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_DEF_MOVING_HPP

// MultiBoris: a level's patches pushed, its state and the modes, and what every layout's steps
//  share:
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

namespace plamn::core
{

enum class MultiBorisMode : std::uint16_t { REF = 0, COPY };

template<auto particle_type, auto boris_mode, typename Backend_t>
struct MultiBorisFunctors;
template<LayoutMode layout, typename ModelAccessor, typename Interpolator>
struct MultiBorisBackend;


// ── MultiBoris state struct / ModelAccessor ───────────────────────────────────────────
// default dispatch: damn's thread pools, core::mkn_xyz::MultiBoris: mkn.gpu streams:
//  doc/core/numerics/particles_synchronised_mover/moving/particles_moving.md

template<typename ModelAccessor, typename Interpolator>
struct MultiBoris
{
    static constexpr auto dim = ModelAccessor::Layout_t::dimension;
    using Model_t             = ModelAccessor::Model_t;
    using Layout_t            = ModelAccessor::Layout_t;
    using Particles_t         = Model_t::particles_type;
    using Electromag_t        = Model_t::electromag_type;
    using Vecfield_t          = Electromag_t::vecfield_type;
    using Field_t             = Vecfield_t::field_type;
    using Particles_v         = Particles_t::view_t;
    using Backend = MultiBorisBackend<Particles_t::layout_mode, ModelAccessor, Interpolator>;

    MultiBoris(double const dt_, ModelAccessor& _accessor)
        : dt{dt_}
        , accessor{_accessor}
    {
    }

    template<MultiBorisMode mode = MultiBorisMode::REF>
    void move(auto const& boxings);

    double const dt;
    ModelAccessor& accessor;

    auto static mesh(std::array<double, dim> const& ms, double const& ts)
    {
        std::array<double, dim> halfDtOverDl;
        std::transform(std::begin(ms), std::end(ms), std::begin(halfDtOverDl),
                       [ts](double const& x) { return 0.5 * ts / x; });
        return halfDtOverDl;
    }
};


template<typename ModelAccessor, typename Interpolator>
template<MultiBorisMode mode>
void MultiBoris<ModelAccessor, Interpolator>::move(auto const& boxings)
{
    Backend::template move_pooled<mode>(*this, boxings);
}

// every patch's non level ghost boxes as a managed span set on in (gpu_nlgb), read by
//  the GPU COPY kernels per patch index: shared by the tiled and flat backends
void prepare_gpu_copy_boxes(auto& in, auto const& boxings)
{
    DAMN_LOG_SCOPE(3, "MultiBoris::prepare_gpu_copy");

    using Box_t   = std::remove_cvref_t<decltype(*in.gpu_nlgb)>::value_type;
    using size_t_ = damn::core::default_span_size_t;

    auto const to_gpu = [&](auto const& patch_boxes) {
        std::vector<size_t_> sizes;
        sizes.reserve(in.accessor.size());
        for (std::size_t i = 0; i < in.accessor.size(); ++i)
            sizes.push_back(patch_boxes(boxings.at(in.accessor[i].patchID())).size());
        std::vector<Box_t, mkn::gpu::ManagedAllocator<Box_t>> block;
        block.reserve(std::accumulate(sizes.begin(), sizes.end(), std::size_t{0}));
        for (std::size_t i = 0; i < in.accessor.size(); ++i)
        {
            auto const& boxes = patch_boxes(boxings.at(in.accessor[i].patchID()));
            block.insert(block.end(), boxes.begin(), boxes.end());
        }
        return mkn::kul::owned_span_set<Box_t, size_t_>(std::move(block), sizes);
    };

    in.gpu_nlgb = to_gpu([](auto const& b) -> auto& { return b.nonLevelGhostBox; });
    in.nlgb     = in.gpu_nlgb.get();
}

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_DEF_MOVING_HPP
