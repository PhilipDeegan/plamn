#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_CHUNKED_SYNCING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_CHUNKED_SYNCING_HPP

// chunked layouts on the host: the domain's movers back into their chunks' gaps:
//  doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md

#include "plamn/core/data/field/field_tiles.hpp"
#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/data/particles/exporting/particles_exporting.hpp"
#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/particle_components.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/errors.hpp"
#include "plamn/core/numerics/boundary_condition/boundary_condition.hpp"
#include "plamn/core/numerics/interpolator/interpolating.hpp"
#include "plamn/core/numerics/interpolator/interpolator.hpp"
#include "plamn/core/numerics/moments/moments.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/particles_moving.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/syncing/detail/def_syncing.hpp"
#include "plamn/core/numerics/pusher/boris.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/geometry/range.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/operators.hpp"

#include "mkn/gpu.hpp"
#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core
{

// chunked layouts (host): the domain's particles that changed cell back into their chunks' gaps
//  (resettle), level ghosts entering the domain into its gaps, no sort while there is room; the
//  same fates as post_move_sync's (PostMoveSyncCells). Not sorted yet, or without slack (a sort
//  each push): post_move_sync's way
template<typename Particles_t>
    requires(is_chunked(Particles_t::layout_mode)
             and Particles_t::alloc_mode == damn::AllocatorMode::CPU)
void post_move_sync(Particles_t& domain, Particles_t& patchGhost, Particles_t& levelGhost,
                    auto const& boxing)
{
    if (!domain.sorted() or !domain.has_slack())
    {
        detail::post_move_sync_all(domain, patchGhost, levelGhost, boxing);
        return;
    }
    PostMoveSyncCells const cells{boxing};
    domain.resettle([&](auto const& cell) { return cells.owned(cell); },
                    [&](auto const& p) {
                        if (cells.to_patch_ghost(p.iCell()))
                            patchGhost.push_back(p);
                    });

    bool appended    = false;
    std::size_t kept = 0;
    for (std::size_t i = 0; i < levelGhost.size(); ++i)
    {
        auto const p     = levelGhost.copy(i);
        auto const& cell = p.iCell();
        if (cells.owned(cell))
        {
            if (!domain.insert(p))
            {
                domain.push_back(p);
                appended = true;
            }
        }
        else if (cells.keep_level_ghost(cell))
        {
            if (kept != i)
                levelGhost.assign(p, kept);
            ++kept;
        }
        else if (cells.to_patch_ghost(cell))
            patchGhost.push_back(p);
    }
    levelGhost.resize(kept);
    if (appended)
        domain.sort();
}


// a layout's own post push step (is_synced_on_move): the chunks' resettle on the host
template<typename Particles_t>
    requires(Particles_t::layout_mode == LayoutMode::SoAChunked
             and Particles_t::alloc_mode == damn::AllocatorMode::CPU)
void synced_on_move(Particles_t& domain, Particles_t& patchGhost, Particles_t& levelGhost,
                    auto const& boxing)
{
    post_move_sync(domain, patchGhost, levelGhost, boxing);
}

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_CHUNKED_SYNCING_HPP
