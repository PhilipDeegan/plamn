#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_DEF_SYNCING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_DEF_SYNCING_HPP

// a population's particles placed in their arrays after an in place push, by cell:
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

// particles by cell after a REF move: doc/core/numerics/particles_synchronised_mover/
//  particles_synchronised_mover.md
// a level ghost lives in one patch only: one in another patch's cell is handed to it as a patch
//  ghost, no other patch has a copy of it to keep instead
namespace detail
{
    template<typename Particles_t>
    void post_move_sync_all(Particles_t& domain, Particles_t& patchGhost, Particles_t& levelGhost,
                            auto const& boxing);
} // namespace detail

template<typename Particles_t>
void post_move_sync(Particles_t& domain, Particles_t& patchGhost, Particles_t& levelGhost,
                    auto const& boxing)
{
    detail::post_move_sync_all(domain, patchGhost, levelGhost, boxing);
}

template<typename Particles_t>
void detail::post_move_sync_all(Particles_t& domain, Particles_t& patchGhost,
                                Particles_t& levelGhost, auto const& boxing)
{
    delete_particles_not_in(domain, boxing.nonLevelGhostBox);
    move_in_ghost_layer(patchGhost, domain, boxing.domainBox, boxing.nonLevelGhostBox);
    move_in_domain(domain, levelGhost, boxing.domainBox);
    move_in_ghost_layer(patchGhost, levelGhost, boxing.domainBox, boxing.nonLevelGhostBox);
    delete_particles_not_in(levelGhost, boxing.ghostBox);
    delete_particles_not_in(domain, boxing.domainBox);
}


// the fate of a particle after a REF move only depends on its cell
template<typename Boxing_t>
struct PostMoveSyncCells
{
    bool owned(auto const& cell) const { return isIn(cell, boxing.domainBox); }

    // domain particles not owned: the patch ghost layer -> patch ghost, else deleted
    bool to_patch_ghost(auto const& cell) const
    {
        return isIn(cell, boxing.domainBox) or isIn(cell, boxing.nonLevelGhostBox);
    }

    // level ghosts not owned: still in the level ghost layer (no patch of the level covers the
    //  cell) -> kept, in another patch's cell -> patch ghost (to_patch_ghost), else deleted
    bool keep_level_ghost(auto const& cell) const
    {
        return !isIn(cell, boxing.domainBox) and isIn(cell, boxing.ghostBox)
               and !isIn(damn::core::Point{cell}, boxing.nonLevelGhostBox);
    }

    Boxing_t const& boxing;
};

template<typename Boxing_t>
PostMoveSyncCells(Boxing_t const&) -> PostMoveSyncCells<Boxing_t>;

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_DEF_SYNCING_HPP
