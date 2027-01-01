#ifndef PLAMN_SOLVER_HYBRID_INITIALIZE_HPP
#define PLAMN_SOLVER_HYBRID_INITIALIZE_HPP

// a hybrid level's data at its creation: the root level from the user's functions, a
//  refined level from its coarser level (B divergence free, E, the particles
//  split), and their moments; a level moved to other ranks (rebalance) keeps its moments
// level: the simulator's services for one level: doc/solver/hybrid/level_steps.md

#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/models/electromag_initializer.hpp"
#include "plamn/core/numerics/ampere/ampere_transformer.hpp"

#include "plamn/amr/level_pairs.hpp"
#include "plamn/amr/refine.hpp"

#include "plamn/solver/hybrid/advance.hpp"
#include "plamn/solver/hybrid/level_steps.hpp"
#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/hybrid/moments.hpp"

#include "plamn/input/population.hpp"
#include "plamn/input/simulation.hpp"

#include "damn/amr/copy_dao.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/untiled.hpp"
#include "damn/core/logger.hpp"

#include "phlop/timing/scope.hpp"

#include <cstddef>
#include <format>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace plamn::solver::hybrid
{
// a hybrid level's initialization in phases (doc/simulator/initialization.md): its fields, its
//  particles, then its moments and what follows from them; each phase from the user's functions,
//  or refined from the coarser level

// level 0's B and E from the user's functions (sim: the input), E's to be from Ohm's law
//  (ohm_fields) once the moments are in. The patches on the pools unless a profile is python
template<auto opts>
void fields_from_functions(HybridModel<opts> const&, auto&& level, input::Simulation const& sim)
{
    DAMN_LOG_SCOPE(1, "hybrid::fields_from_functions");
    if (level.number() > 0)
        throw std::runtime_error("plamn: a refined level's fields from the functions, not yet");
    auto const fill = [&](auto& patch) {
        core::ElectromagInitializer<opts.dimension>{sim.electromag}(patch.em, patch.layout);
    };
    if (input::python(sim.electromag.magnetic))
        level.per_patch(fill);
    else
        level.per_patch_threaded(fill, "fields_from_functions");
    level.copy(damn::amr::fill_ghosts, "EM_B");
    // a node on a periodic boundary is initialized twice (at 0 and at L; they differ where the
    //  profile is not periodic): every patch holding it takes the max of its copies, once, after
    //  the ghost fill (the max runs over whole ghost overlaps), before anything reads B
    level.copy(damn::amr::max_borders, "EM_B");
    level.copy(damn::amr::fill_ghosts, "EM_E");
    level.check_set("EM_B", "root initialization"); // E: from Ohm's law
}

// every population's domain particles from its initializer (the input's: Maxwellian), the
//  draws on the pools. A python profile's patches evaluated first, one after the other on this
//  thread (it holds the GIL), the draws after; else each patch evaluates its own
template<auto opts>
void load_particles(HybridModel<opts> const&, auto&& level)
{
    DAMN_LOG_SCOPE(1, "hybrid::load_particles");
    using Patch_t    = HybridModel<opts>::Patch_t;
    using Factory    = Patch_t::Types::ParticleInitializerFactory_t;
    using Maxwellian = Factory::Maxwellian;
    using Load       = Maxwellian::PatchLoad;

    bool python = false;
    level.per_patch([&](auto& patch) {
        for (auto const& pop : patch.ions)
            python = python or input::python(pop.input());
    });
    if (!python)
        return level.per_patch_threaded(
            [](auto& patch) {
                for (auto& pop : patch.ions)
                    Factory::maxwellian(pop.input())
                        .loadParticles(pop.domainParticles(), patch.layout);
            },
            "load_particles");

    struct Prepared
    {
        Maxwellian maxwellian;
        Load load;
    };
    std::unordered_map<Patch_t const*, std::vector<Prepared>> prepared;
    level.per_patch([&](auto& patch) {
        auto& of = prepared[&patch];
        of.reserve(patch.ions.size());
        for (auto const& pop : patch.ions)
        {
            auto maxwellian = Factory::maxwellian(pop.input());
            auto load       = maxwellian.prepare(patch.layout);
            of.emplace_back(std::move(maxwellian), std::move(load));
        }
    });
    level.per_patch_threaded(
        [&](auto& patch) {
            auto const* of = prepared.at(&patch).data(); // in the populations' order
            for (auto& pop : patch.ions)
            {
                of->maxwellian.draw(pop.domainParticles(), of->load);
                ++of;
            }
        },
        "load_particles");
}

// a level's moments from its particles: the domain's, a refined level's level ghosts too (each
//  held by one patch, at the coarser step's start), completed across patch borders; a refined
//  level's totals on its level ghosts the coarser level's
template<auto opts>
void level_moments(auto&& level)
{
    detail::deposit_level<opts, core::ParticleType::Domain>(level);
    if (level.number() > 0)
        detail::deposit_level<opts, core::ParticleType::LevelGhost>(level, 0.);
    fill_ion_borders(level);
    compute_moments<opts>(level);
    level.fill_moment_level_ghosts();
}

// J from B, the electrons, E from Ohm's law over the moments, its ghosts (level 0: its own
//  patches', a refined level's from the coarser level at t)
template<auto opts>
void ohm_fields(HybridModel<opts> const& model, auto&& level, double const t)
{
    using Patch_t = HybridModel<opts>::Patch_t;
    ampere_ohm<&Patch_t::em>(model, level);
    if (level.number() == 0)
    {
        level.copy(damn::amr::fill_ghosts, "EM_E");
        level.check_set("EM_E", "root initialization");
    }
    else
        level.fill_electric_ghosts("EM_E", t);
}

// a new level's B from the coarser level's: refined, then the divergence free touch up (its
//  ghosts are filled after, by the magnetic ghost fill)
template<auto opts>
void refine_magnetic(HybridModel<opts> const&, auto&& level)
{
    using Patch_t = HybridModel<opts>::Patch_t;
    level.refine(amr::FieldRefiner{}, damn::amr::LevelRegion::Interior,
                 amr::vector_pairs("EM_B", "EM_B"));
    auto& ld = level.data();
    for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
    {
        auto& patch       = *ld.data[i];
        auto constexpr gw = Patch_t::field_ghost_width;
        damn::amr::with_untiled_resources<gw>(
            patch.emB, [&](auto const& B) { // tiled: untiled copies
                amr::divergence_free_touch_up(B, ld.patches[i].box, ld.patches[i].box,
                                              level.mesh_size());
            });
    }
}

// chunked layouts: chunks before the first push
template<auto opts>
void sort_refined_particles(HybridModel<opts> const&, auto&& level)
{
    if constexpr (core::is_chunked(opts.layout_mode))
        level.per_patch([](auto& patch) {
            for (auto& pop : patch.ions)
                for (auto* ps : {&pop.domainParticles(), &pop.levelGhostParticles(),
                                 &pop.levelGhostParticlesOld()})
                    if (!ps->sorted())
                        ps->sort();
        });
}

// J from B (E refined, or from the functions with its level ghosts)
template<auto opts>
void ampere_fields(HybridModel<opts> const&, auto&& level)
{
    level.per_patch(
        [&](auto& patch) { core::HybridAmpereTransformer{}(patch.layout, patch.em.B, patch.J); });
}

// a refined level's moments and J from its particles: as the ions moved (advance.hpp), the
//  domain particles, the level ghosts (each held by one patch), then the border sums
template<auto opts>
void refined_moments(HybridModel<opts> const& model, auto&& level)
{
    level_moments<opts>(level);
    ampere_fields(model, level);
}

// a refined level's B and E from the coarser level at t, their ghosts too
template<auto opts>
void refine_fields(HybridModel<opts> const& model, auto&& level, double const t)
{
    refine_magnetic(model, level);
    level.refine(amr::FieldRefiner{}, damn::amr::LevelRegion::Interior,
                 amr::vector_pairs("EM_E", "EM_E"));
    level.fill_magnetic_ghosts("EM_B", t);
    level.fill_electric_ghosts("EM_E", t);
}

// a refined level's domain particles split from the coarser level's
template<auto opts>
void refine_particles(HybridModel<opts> const& model, auto&& level)
{
    level.refine(amr::ParticleSplitter<typename HybridModel<opts>::Splitter_t>{},
                 damn::amr::LevelRegion::Interior, model.particle_routes->interior_splits);
}

// a refined level's level ghost particles split from the coarser level's domain particles, as at
//  the coarser step's end (the old ones, and the current ones a copy)
template<auto opts>
void split_level_ghosts(HybridModel<opts> const& model, auto&& level)
{
    level.refine(amr::ParticleSplitter<typename HybridModel<opts>::Splitter_t>{},
                 damn::amr::LevelRegion::LevelGhosts, model.particle_routes->old_ghost_splits);
    own_level_ghosts(level, /*new_ghosts=*/false);
    level.per_patch([](auto& patch) {
        for (auto& pop : patch.ions)
            pop.levelGhostParticles() = pop.levelGhostParticlesOld();
    });
}

// a refined level from its coarser level at t: B, E and the particles, the level ghost particles
//  split from it, then the moments and J
template<auto opts>
void initialize_refined(HybridModel<opts> const& model, auto&& level, double const t)
{
    DAMN_LOG_SCOPE(1, "hybrid::initialize_refined");
    refine_fields(model, level, t);
    refine_particles(model, level);
    split_level_ghosts(model, level);
    sort_refined_particles(model, level);
    refined_moments(model, level);
}

} // namespace plamn::solver::hybrid

#endif // PLAMN_SOLVER_HYBRID_INITIALIZE_HPP
