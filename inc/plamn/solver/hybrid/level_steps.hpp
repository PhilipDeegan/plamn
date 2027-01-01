#ifndef PLAMN_SOLVER_HYBRID_LEVEL_STEPS_HPP
#define PLAMN_SOLVER_HYBRID_LEVEL_STEPS_HPP

// a hybrid level and its coarser hybrid level around the finer level's substeps:
//  doc/solver/hybrid/level_steps.md

#include "plamn/core/data/particles/exporting/particles_exporting.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/faraday/faraday_transformer.hpp"

#include "plamn/amr/coarsen.hpp"
#include "plamn/amr/level_pairs.hpp"
#include "plamn/amr/refine.hpp"

#include "plamn/solver/hybrid/electron/closures.hpp"
#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/work_timeline.hpp"

#include "damn/amr/copy_dao.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/level_transform.hpp"
#include "damn/core/data/grid/level_fields.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/logger.hpp"

#include "phlop/timing/scope.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::solver::hybrid
{
// the step's start: old E, B, ion charge density and flux = the current ones, one level copy
//  (unified memory: a launch per 128 buffers)
template<auto opts>
void prepare_step(HybridModel<opts> const&, auto&& level)
{
    damn::core::level_copy<opts.alloc_mode>(
        level,
        [](auto& patch, auto& f) {
            for (std::size_t i = 0; i < 3; ++i)
                f.add(patch.oldB[i]), f.add(patch.oldE[i]), f.add(patch.oldChargeFlux[i]);
            f.add(patch.oldChargeDensity);
        },
        [](auto& patch, auto& f) {
            for (std::size_t i = 0; i < 3; ++i)
                f.add(patch.emB[i]), f.add(patch.emE[i]), f.add(patch.chargeFlux[i]);
            f.add(patch.chargeDensity);
        });
}

// a level ghost particle lives in one patch, its cell's owner (Surroundings): the others' copies
//  of a split dropped, old (initialization, regrid, restart) or new (coarse step)
void own_level_ghosts(auto&& level, bool const new_ghosts)
{
    level.per_patch_threaded([&](auto& patch) {
        if (patch.level_ghost_not_owned.empty())
            return;
        for (auto& pop : patch.ions)
        {
            auto& ghosts = new_ghosts ? pop.levelGhostParticlesNew() : pop.levelGhostParticlesOld();
            core::delete_particles_in(ghosts, patch.level_ghost_not_owned);
            // the chunks are the caller's to rebuild after a deletion: selected by them later
            //  (the exchanges, a regrid)
            using Particles_t = std::decay_t<decltype(ghosts)>;
            if constexpr (core::is_chunked(Particles_t::layout_mode))
                ghosts.template on_moved<core::ParticleType::LevelGhost>();
        }
    });
}

// the coarser level is at the end of its step: the level ghost particles of then, split from its
//  domain particles
template<auto opts>
void first_step(HybridModel<opts> const& model, auto&& level)
{
    using Splitter_t = HybridModel<opts>::Splitter_t;
    level.per_patch([](auto& patch) {
        for (auto& pop : patch.ions)
            pop.levelGhostParticlesNew().clear();
        for (auto& e : patch.fluxSumE)
            e.zero();
    });
    {
        TimelinePhase const in{level.timeline, level.ln, "op", "ghost_split"};
        level.refine(amr::ParticleSplitter<Splitter_t>{}, damn::amr::LevelRegion::LevelGhosts,
                     model.particle_routes->new_ghost_splits);
    }
    TimelinePhase const in{level.timeline, level.ln, "op", "own_level_ghosts"};
    own_level_ghosts(level, /*new_ghosts=*/true);
}

template<auto opts>
void last_step(HybridModel<opts> const&, auto&& level)
{
    level.per_patch([](auto& patch) {
        for (auto& pop : patch.ions)
        {
            std::swap(pop.levelGhostParticlesNew(), pop.levelGhostParticlesOld());
            pop.levelGhostParticlesNew().clear();
            pop.levelGhostParticles() = pop.levelGhostParticlesOld();
        }
    });
}

// the finest level's share of the coarser level's reflux, per substep: the time average of E over
//  them (coarser finer levels accumulate theirs when synchronized)
template<auto opts>
void accumulate_flux_sum(HybridModel<opts> const&, auto&& level, double const coef)
{
    for (std::size_t i = 0; i < 3; ++i)
        damn::amr::level_transform::on_regions<typename HybridModel<opts>::Patch_t>(
            level, [i](auto& patch) { return std::tie(patch.fluxSumE[i], patch.emAvg.E[i]); },
            [coef] DAMN_ALL(double& sum, double const avg) { sum += coef * avg; });
}

// the charge density and charge flux; their ghosts are the caller's
void coarsen_moments(auto&& level)
{
    static auto const moments = [] { // the same every step: built once (read only after)
        auto out = amr::vector_pairs("ions_charge_flux", "ions_charge_flux");
        out.push_back({"ions_charge_density", "ions_charge_density", ""});
        return out;
    }();
    level.coarsen(amr::MomentsCoarsener{}, moments);
}

// both at t: the populations' moments, the mass density and the bulk velocity stay the coarser
//  level's own
template<auto opts>
void synchronize(HybridModel<opts> const& model, auto&& level, double const t)
{
    DAMN_LOG_SCOPE(1, "Simulator::synchronize_");
    auto coarse             = level.coarser();
    static auto const E     = amr::vector_pairs("EM_E", "EM_E"),
                      avg_E = amr::vector_pairs("EMAvg_E", "EM_fluxSum_E");

    level.coarsen(amr::ElectricFieldCoarsener{}, E);
    coarsen_moments(level);
    synchronize_level(model, level); // the closure's (polytropic: Pe)

    // reflux: the coarser Eavg under the fine level is the fine one's time average
    level.coarsen(amr::ElectricFieldCoarsener{}, avg_E);
    coarse.copy(damn::amr::fill_ghosts, "EMAvg_E");
    auto const dt = level.coarse_dt();
    damn::amr::level_transform::on_level<typename HybridModel<opts>::Patch_t>(
        core::FaradayTransformer{dt}, coarse,
        [](auto& patch) { return std::tie(patch.Bold, patch.emAvg.E, patch.em.B); });
    coarse.fill_magnetic_ghosts("EM_B", t);
    if (coarse.number() > 0)
        accumulate_flux_sum(model, coarse, coarse.substep_weight());

    // ghosts after the coarsening
    coarse.fill_electric_ghosts("EM_E", t);
    coarse.copy(damn::amr::fill_ghosts, "IonMoments");
}

} // namespace plamn::solver::hybrid

#endif // PLAMN_SOLVER_HYBRID_LEVEL_STEPS_HPP
