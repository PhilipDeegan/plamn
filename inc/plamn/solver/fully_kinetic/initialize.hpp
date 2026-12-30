#ifndef PLAMN_SOLVER_FULLY_KINETIC_INITIALIZE_HPP
#define PLAMN_SOLVER_FULLY_KINETIC_INITIALIZE_HPP

// a fully kinetic level's data at its creation, level 0 from the user's functions: B and E
//  (E^{-1/2}: 0), every species' particles (x^0, v^{-1/2}: the
//  Maxwellian's draws, no half step back). The patches on the pools unless a profile is python
//  (doc/solver/fully_kinetic/advance.md)

#include "plamn/core/data/ions/particle_initializers/particle_initializer_factory.hpp"
#include "plamn/core/models/electromag_initializer.hpp"

#include "plamn/solver/fully_kinetic/level.hpp"
#include "plamn/solver/fully_kinetic/level_steps.hpp"
#include "plamn/solver/fully_kinetic/model.hpp"

#include "plamn/input/population.hpp"
#include "plamn/input/simulation.hpp"

#include "damn/amr/copy_dao.hpp"

#include <stdexcept>

namespace plamn::solver::fully_kinetic
{
template<auto opts>
void fields_from_functions(FKModel<opts> const& model, FKLevel<opts> level,
                           input::Simulation const& sim);

template<auto opts>
void load_particles(FKModel<opts> const& model, FKLevel<opts> level);



template<auto opts>
void fields_from_functions(FKModel<opts> const&, FKLevel<opts> level, input::Simulation const& sim)
{
    if (level.number() > 0)
        throw std::runtime_error("plamn fully kinetic: a refined level's fields, not yet");
    auto const fill = [&](auto& patch) {
        core::ElectromagInitializer<opts.dimension>{sim.electromag}(patch.em, patch.layout);
        for (auto& c : patch.em.E) // E^{-1/2}: 0
            c.zero();
    };
    if (input::python(sim.electromag.magnetic))
        level.per_patch(fill);
    else
        level.per_patch_threaded(fill);
    level.fill_ghosts(Keys::B);
    // a node on a periodic boundary is initialized twice: each patch holding it takes the max
    //  of its copies, once, after the ghost fill (as the hybrid model's)
    hierarchy::copy(level.hierarchy, level.models, level.number(), damn::amr::max_borders, Keys::B);
    level.fill_ghosts(Keys::E);
}

template<auto opts>
void load_particles(FKModel<opts> const&, FKLevel<opts> level)
{
    bool python = false;
    level.per_patch([&](auto& patch) {
        patch.for_each_species([&](auto& species) {
            for (auto const& pop : species.populations)
                python = python or input::python(pop.input());
        });
    });
    auto const load = [](auto& patch) {
        using Layout_t = std::remove_cvref_t<decltype(patch)>::Layout_t;
        patch.for_each_species([&](auto& species) {
            using Particles_t = std::remove_cvref_t<decltype(species)>::Particles_t;
            using Factory     = core::ParticleInitializerFactory<Particles_t, Layout_t>;
            for (auto& pop : species.populations)
                Factory::maxwellian(pop.input()).loadParticles(pop.domainParticles(), patch.layout);
        });
    };
    if (python) // the profiles hold the GIL: on this thread
        level.per_patch(load);
    else
        level.per_patch_threaded(load);
}

} // namespace plamn::solver::fully_kinetic

#endif // PLAMN_SOLVER_FULLY_KINETIC_INITIALIZE_HPP
