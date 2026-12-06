#ifndef PLAMN_SOLVER_HYBRID_RESTARTS_HPP
#define PLAMN_SOLVER_HYBRID_RESTARTS_HPP

// what a restart holds of a hybrid level, and what the level rebuilds from it

#include "plamn/core/data/electrons/closures.hpp"
#include "plamn/core/data/particles/particle_iteration.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/ampere/ampere_transformer.hpp"

#include "plamn/amr/refine.hpp"

#include "plamn/solver/hybrid/electron/closures.hpp"
#include "plamn/solver/hybrid/level_steps.hpp"
#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/hybrid/moments.hpp"

#include "damn/amr/level_map.hpp"
#include "damn/core/def.hpp"

#include <initializer_list>
#include <string>
#include <vector>

namespace plamn::solver::hybrid
{
// the resources a restart stores
template<auto opts>
MKN_KUL_FN_SIG_RET std::vector<std::string> restart_names(HybridModel<opts> const& model)
{
    std::vector<std::string> names;
    for (auto const* em : {"EM_B", "EM_E"})
        for (auto const* c : {"_x", "_y", "_z"})
            names.push_back(std::string{em} + c);
    // the totals a synchronization coarsened: not the populations' sum on a coarser level
    names.push_back("ions_charge_density");
    for (auto const* c : {"_x", "_y", "_z"})
        names.push_back(std::string{"ions_charge_flux"} + c);
    using Particles_t = HybridModel<opts>::Patch_t::Particles_t;
    for (auto const& pop : model.population_names)
    {
        names.push_back(pop + "_domain");
        if constexpr (core::SlotCelledParticles_c<Particles_t>
                      or (core::is_tiled(Particles_t::layout_mode)
                          and core::is_chunked(Particles_t::layout_mode))) // after its columns:
            //  their cells (chunked tiles: stored as one such array)
            names.push_back(pop + "_domain_counts");
        for (auto const* m : {"_density", "_charge_density", "_flux_x", "_flux_y", "_flux_z"})
            names.push_back(pop + m);
    }
    for (auto const& name : core::hybrid::electron_restart_names(*model.electron_closure))
        names.push_back(name);
    return names;
}

// around a restart's writing (writing: true before, false after). SoAChunked: the particles
//  written without the domains' gaps, laid out again after, as loading does (the same memory
//  order then on both sides of a restart)
template<auto opts>
void restart_writing(HybridModel<opts> const&, auto&& level, bool const writing)
{
    using Particles_t = HybridModel<opts>::Patch_t::Particles_t;
    if constexpr (core::is_chunked(Particles_t::layout_mode))
        level.per_patch([&](auto& patch) {
            for (auto& pop : patch.ions)
                writing ? pop.domainParticles().compact() : pop.domainParticles().sort();
        });
}

// what the running level holds between steps, from what was stored: the particles' maps, the
//  level ghost particles (split from the coarser level, as first_step does), the mass density and
//  bulk velocity (from the populations'), J (from B)
template<auto opts>
void restart_loaded(HybridModel<opts> const& model, auto&& level)
{
    using damn::amr::LevelRegion;
    using Splitter_t = HybridModel<opts>::Splitter_t;
    level.per_patch([](auto& patch) {
        for (auto& pop : patch.ions)
        {
            if constexpr (requires { pop.domainParticles().remap(); })
                pop.domainParticles().remap();
            if constexpr (core::SlotCelledParticles_c<decltype(pop.domainParticles())>)
                pop.domainParticles().adopt_counts();
            if constexpr (requires { pop.domainParticles().compact(); }) // SoAChunked
                pop.domainParticles().sort(); // the gaps as at initialization
        }
    });
    if (level.number() > 0)
    {
        level.refine(amr::ParticleSplitter<Splitter_t>{}, LevelRegion::LevelGhosts,
                     model.particle_routes->old_ghost_splits);
        own_level_ghosts(level, /*new_ghosts=*/false);
        level.per_patch([](auto& patch) {
            for (auto& pop : patch.ions)
                pop.levelGhostParticles() = pop.levelGhostParticlesOld();
        });
    }
    // the mass density and bulk velocity from the populations' (stored); the charge density and
    //  flux as stored (coarsened where a finer level was synchronized)
    compute_bulk_velocity<opts>(level);
    level.per_patch(
        [&](auto& patch) { core::HybridAmpereTransformer{}(patch.layout, patch.em.B, patch.J); });
    restart_loaded_level(model, level); // the closure's state from what was stored
}

} // namespace plamn::solver::hybrid

#endif // PLAMN_SOLVER_HYBRID_RESTARTS_HPP
