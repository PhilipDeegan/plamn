#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_CHUNKED_SYNCING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_CHUNKED_SYNCING_HPP

// chunked layouts on the host: the domain's movers back into their chunks' gaps:
//  doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md

#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/syncing/detail/def_syncing.hpp"

#include "damn/core/memory/allocators.hpp"

#include <cstddef>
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
    if constexpr (Particles_t::cells_in_slots)
        if (!domain.sorted() or !domain.has_slack())
        {
            detail::post_move_sync_all(domain, patchGhost, levelGhost, boxing);
            return;
        }
    PostMoveSyncCells const cells{boxing};
    if constexpr (Particles_t::cells_in_slots)
    {
        domain.resettle([&](auto const& cell) { return cells.owned(cell); },
                        [&](auto const& p) {
                            if (cells.to_patch_ghost(p.iCell()))
                                patchGhost.push_back(p);
                        });
        post_move_sync_level_ghosts_(domain, patchGhost, levelGhost, cells);
    }
    else
    { // the leavers collected (the thread's scratch), each array's arrivals reserved at once
        using Particle_t = Particle<Particles_t::dimension>;
        static thread_local std::vector<Particle_t> into_domain, into_patch_ghost;
        into_domain.clear();
        into_patch_ghost.clear();
        auto const leave = [&](auto const& p) {
            if (cells.owned(p.iCell()))
                into_domain.push_back(p);
            else if (cells.to_patch_ghost(p.iCell()))
                into_patch_ghost.push_back(p);
        };
        domain.resettle([&](auto const& cell) { return cells.owned(cell); }, leave);
        levelGhost.resettle([&](auto const& cell) { return cells.keep_level_ghost(cell); }, leave);
        domain.append_all(into_domain);
        patchGhost.append_all(into_patch_ghost);
    }
}

template<typename Particles_t>
void post_move_sync_level_ghosts_(Particles_t& domain, Particles_t& patchGhost,
                                  Particles_t& levelGhost, auto const& cells)
{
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
