#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_PARTICLES_SYNCING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_PARTICLES_SYNCING_HPP

// after a push: a population's arrays placed, by its layout's own step or the generic one:
//  doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md

#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/syncing/detail/chunked_syncing.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/syncing/detail/def_syncing.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/syncing/detail/soa_chunked_syncing_mkn.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/syncing/detail/tiled_syncing.hpp"

namespace plamn::core
{

// after a push with spec: a population's arrays placed, by its layout's own step when it syncs
//  on move, else by the generic post_move_sync
template<MoveSpec spec, typename Particles_t>
    requires(is_synced_on_move<spec, Particles_t::layout_mode>())
void post_push_sync(Particles_t& domain, Particles_t& patchGhost, Particles_t& levelGhost,
                    auto const& boxing)
{
    synced_on_move(domain, patchGhost, levelGhost, boxing);
}
template<MoveSpec spec, typename Particles_t>
    requires(!is_synced_on_move<spec, Particles_t::layout_mode>())
void post_push_sync(Particles_t& domain, Particles_t& patchGhost, Particles_t& levelGhost,
                    auto const& boxing)
{
    post_move_sync(domain, patchGhost, levelGhost, boxing);
}

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_PARTICLES_SYNCING_HPP
