#ifndef PLAMN_MODELS_RESTART_PATCH_HPP
#define PLAMN_MODELS_RESTART_PATCH_HPP

// a patch as a restart reads and writes it, where a domain array's slots hold no cell

#include "plamn/core/data/particles/particle_iteration.hpp"

namespace plamn::models
{
// a patch some of whose domain arrays' slots hold no cell: one array type (a hybrid patch's), or
//  one per species (a fully kinetic patch's)
template<typename Patch>
concept SlotCelledPatch
    = (requires { typename Patch::Particles_t; }
       and core::SlotCelledParticles_c<typename Patch::Particles_t>)
      or (requires {
             typename Patch::IonParticles_t;
             typename Patch::ElectronParticles_t;
         }
          and (core::SlotCelledParticles_c<typename Patch::IonParticles_t>
               or core::SlotCelledParticles_c<typename Patch::ElectronParticles_t>));

// its resources, and the domain arrays' particles per cell where their slots hold no cell. Not
//  among the patch's own resources: regrid would move them as box data
template<typename Patch>
struct RestartPatch
{
    Patch* patch;
};
} // namespace plamn::models

#endif // PLAMN_MODELS_RESTART_PATCH_HPP
