#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_DEF_SYNCING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_DEF_SYNCING_HPP

// a population's particles placed in their arrays after an in place push, by cell:
//  doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md

#include "plamn/core/data/particles/exporting/particles_exporting.hpp"
#include "plamn/core/data/particles/particles_def.hpp"

#include "damn/core/geometry/point.hpp"

// particles by cell after a REF move: doc/core/numerics/particles_synchronised_mover/
//  particles_synchronised_mover.md
// a level ghost lives in one patch only: one in another patch's cell is handed to it as a patch
//  ghost, no other patch has a copy of it to keep instead
namespace plamn::core::detail
{
template<typename Particles_t>
void post_move_sync_all(Particles_t& domain, Particles_t& patchGhost, Particles_t& levelGhost,
                        auto const& boxing);
} // namespace plamn::core::detail


namespace plamn::core
{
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
