#ifndef PLAMN_SOLVER_HYBRID_LEVEL_STEPS_HPP
#define PLAMN_SOLVER_HYBRID_LEVEL_STEPS_HPP

// a hybrid level and its coarser hybrid level around the finer level's substeps:
//  doc/solver/hybrid/level_steps.md

#include "plamn/core/data/field/field_tiles.hpp"
#include "plamn/core/data/field/level_fields.hpp"
#include "plamn/core/data/particles/exporting/particles_exporting.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/faraday/faraday_transformer.hpp"

#include "plamn/amr/coarsen.hpp"
#include "plamn/amr/level_pairs.hpp"
#include "plamn/amr/refine.hpp"

#include "plamn/solver/hybrid/electron/closures.hpp"
#include "plamn/solver/hybrid/model.hpp"

#include "damn/amr/copy.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/core/logger.hpp"

#include "phlop/timing/scope.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::solver::hybrid
{
// the step's start: old E and B = the current ones, one level copy (unified memory: a launch
//  per 128 buffers)
template<auto opts>
void prepare_step(HybridModel<opts> const&, auto&& level)
{
    core::level_copy<opts.alloc_mode>(
        level,
        [](auto& patch, auto& f) {
            for (std::size_t i = 0; i < 3; ++i)
                f.add(patch.oldB[i]), f.add(patch.oldE[i]);
        },
        [](auto& patch, auto& f) {
            for (std::size_t i = 0; i < 3; ++i)
                f.add(patch.emB[i]), f.add(patch.emE[i]);
        });
}

// a level ghost particle lives in one patch, its cell's owner (Surroundings): the others' copies
//  of a split dropped, old (initialization, regrid, restart) or new (coarse step)
void own_level_ghosts(auto&& level, bool const new_ghosts)
{
    level.per_patch([&](auto& patch) {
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
    level.refine(amr::ParticleSplitter<Splitter_t>{}, damn::amr::LevelRegion::LevelGhosts,
                 model.particle_routes->new_ghost_splits);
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
void accumulate_flux_sum(auto&& level, double const coef)
{
    level.per_patch([&](auto& patch) {
        for (std::size_t i = 0; i < 3; ++i)
        { // the same tiling: their buffers pair up
            static thread_local std::vector<double const*> avg; // patches run concurrently
            avg.clear();
            core::for_each_buffer(std::as_const(patch.avgE[i]),
                                  [&](auto const* data, auto) { avg.push_back(data); });
            std::size_t b = 0;
            core::for_each_buffer(patch.fluxSumE[i], [&](auto* sum, auto const values) {
                auto const* a = avg[b++];
                for (std::size_t k = 0; k < values; ++k)
                    sum[k] += coef * a[k];
            });
        }
    });
}

// the charge density and charge flux; their ghosts are the caller's
void coarsen_moments(auto&& level)
{
    static auto const moments = [] { // the same every step: built once (read only after)
        auto out = amr::vector_pairs("ions_charge_flux", "ions_charge_flux");
        for (auto const& pair : amr::vector_pairs("ions_charge_fluxE", "ions_charge_fluxE"))
            out.push_back(pair); // on the E nodes: as E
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
    coarse.per_patch([&](auto& patch) {
        core::FaradayTransformer{}(patch.layout, patch.Bold, patch.emAvg.E, patch.em.B, dt);
    });
    coarse.fill_magnetic_ghosts("EM_B", t);
    if (coarse.number() > 0)
        accumulate_flux_sum(coarse, coarse.substep_weight());

    // ghosts after the coarsening
    coarse.fill_electric_ghosts("EM_E", t);
    coarse.copy(damn::amr::fill_ghosts, "IonMoments");
}

} // namespace plamn::solver::hybrid

#endif // PLAMN_SOLVER_HYBRID_LEVEL_STEPS_HPP
