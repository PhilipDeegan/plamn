#ifndef PLAMN_SOLVER_FULLY_KINETIC_MOMENTS_HPP
#define PLAMN_SOLVER_FULLY_KINETIC_MOMENTS_HPP

// a fully kinetic level's moments, for the diagnostics only (the step deposits its own J and
//  rho): every population's density, charge density and flux from its domain particles, the
//  patches' ghost nodes' shares added to the patches owning them, then each species' totals

#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"

#include "plamn/solver/fully_kinetic/level.hpp"
#include "plamn/solver/fully_kinetic/level_steps.hpp"
#include "plamn/solver/hybrid/moments.hpp"

#include <type_traits>

namespace plamn::solver::fully_kinetic
{
// the key of the populations' moments' border sum (registered at setup)
inline constexpr char const* moments_key = "FK_moments";

template<auto opts>
void level_moments(FKLevel<opts> level);



template<auto opts>
void level_moments(FKLevel<opts> level)
{
    level.per_patch_threaded([](auto& patch) {
        using Patch_t = std::remove_cvref_t<decltype(patch)>;
        patch.for_each_species([&](auto& species) {
            using Species_t     = std::remove_cvref_t<decltype(species)>;
            auto constexpr spec = Species_t::depositor_spec;
            // a patch on this thread: the depositor's own threads off
            auto constexpr serial = core::DepositorSpec{spec.layout, spec.alloc,
                                                        core::ExecSpec{spec.exec.backend, true}};
            SpeciesAccessor<Patch_t, Species_t> accessor{patch, species};
            core::ParticlesDepositor<serial, decltype(accessor)> depositor{accessor};
            depositor.template operator()<core::ParticleType::Domain>().join();
        });
    });
    level.sum_borders(moments_key);
    level.per_patch_threaded([](auto& patch) {
        patch.for_each_species([](auto& species) {
            hybrid::ion_moments<opts.alloc_mode>(species.populations,
                                                 [&](auto&& fn) { fn(species.populations); });
        });
    });
}

} // namespace plamn::solver::fully_kinetic

#endif // PLAMN_SOLVER_FULLY_KINETIC_MOMENTS_HPP
