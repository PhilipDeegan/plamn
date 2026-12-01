#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_TILED_SYNCING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_TILED_SYNCING_HPP

// tiled layouts: a tile's sync, then once per patch:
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

// tiled layouts: a tile only holds particles whose cell it (clamp) owns, and emplace_back
// routes by that same owner, so tile ti of each array is only ever written from tile ti:
// distinct tiles can be synced concurrently, then post_move_sync_finalize once per patch

// AoSCMTS: only the cells of a tile's ghost layer outside the patch domain are visited, through
// the tile's cellmap. Level ghosts only live in patch border tiles
template<typename Particles_t>
    requires(Particles_t::layout_mode == LayoutMode::AoSCMTS)
void post_move_sync_tile(Particles_t& domain, Particles_t& patchGhost, Particles_t& levelGhost,
                         auto const& boxing, std::size_t const ti)
{
    PostMoveSyncCells const cells{boxing};
    thread_local std::vector<std::size_t> erased;

    {
        auto& tile        = domain()[ti];
        auto& ps          = tile();
        auto const reach  = damn::core::grow(*tile, domain.ghost_cells()); // the tile's cellmap box
        bool const inside = boxing.domainBox * reach == reach;
        if (ps.size() and !inside) // else interior tile, every particle is owned
        {
            erased.clear();
            damn::core::for_each_point(reach, [&](auto const& cell) {
                if (cells.owned(cell))
                    return;
                bool const to_patch_ghost = cells.to_patch_ghost(cell);
                for (auto const idx : ps.map(cell))
                {
                    if (to_patch_ghost)
                        patchGhost()[ti]().emplace_back(ps[idx]);
                    erased.push_back(idx);
                }
            });
            domain.erase_in_tile(ti, erased);
        }
    }

    auto& ps = levelGhost()[ti]();
    erased.clear();
    for (std::size_t idx = 0; idx < ps.size(); ++idx)
    {
        auto const& cell = ps[idx].iCell();
        if (cells.owned(cell))
            domain()[ti]().emplace_back(ps[idx]);
        else if (cells.keep_level_ghost(cell))
            continue;
        else if (cells.to_patch_ghost(cell))
            patchGhost()[ti]().emplace_back(ps[idx]);
        erased.push_back(idx);
    }
    levelGhost.erase_in_tile(ti, erased);
}

// sizes and views of the arrays post_move_sync_tile wrote to, once all tiles are synced
template<typename Particles_t>
void post_move_sync_finalize(Particles_t& domain, Particles_t& patchGhost, Particles_t& levelGhost)
{
    domain.on_appended();
    patchGhost.on_appended();
    levelGhost.on_appended();
}

template<typename Particles_t>
    requires(Particles_t::layout_mode == LayoutMode::AoSCMTS)
void post_move_sync(Particles_t& domain, Particles_t& patchGhost, Particles_t& levelGhost,
                    auto const& boxing)
{
    for (std::size_t ti = 0; ti < domain().size(); ++ti)
        post_move_sync_tile(domain, patchGhost, levelGhost, boxing, ti);
    post_move_sync_finalize(domain, patchGhost, levelGhost);
}

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_TILED_SYNCING_HPP
