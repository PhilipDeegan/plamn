#ifndef PLAMN_SOLVER_FULLY_KINETIC_RESTARTS_HPP
#define PLAMN_SOLVER_FULLY_KINETIC_RESTARTS_HPP

// what a restart holds of a fully kinetic level: B^n, E^{n-1/2} and every species' domain
//  particles (x^n, v^{n-1/2}); the step's other fields it recomputes

#include "plamn/core/data/particles/particle_iteration.hpp"
#include "plamn/core/data/particles/particles_def.hpp"

#include "plamn/solver/fully_kinetic/level.hpp"
#include "plamn/solver/fully_kinetic/level_steps.hpp"
#include "plamn/solver/fully_kinetic/model.hpp"
#include "plamn/solver/fully_kinetic/moments.hpp"

#include "damn/core/def.hpp"

#include <cstddef>
#include <initializer_list>
#include <string>
#include <type_traits>
#include <vector>

namespace plamn::solver::fully_kinetic
{
template<auto opts>
MKN_KUL_FN_SIG_RET std::vector<std::string> restart_names(FKModel<opts> const& model);
// around a restart's writing (writing: true before, false after), ld the level's data. Chunked:
//  the domains written without their gaps, laid out again after, as loading does
template<auto opts>
void restart_writing(FKModel<opts> const& model, auto& ld, bool writing);
// what the running level holds between steps, from what was stored: the domains' maps and
//  chunks, the fields' ghosts, its moments (not stored)
template<auto opts>
void restart_loaded(FKModel<opts> const& model, FKLevel<opts> level);



template<auto opts>
MKN_KUL_FN_SIG_RET std::vector<std::string> restart_names(FKModel<opts> const& model)
{
    std::vector<std::string> names;
    for (auto const* em : {"EM_B", "EM_E"})
        for (auto const* c : {"_x", "_y", "_z"})
            names.push_back(std::string{em} + c);
    using Patch_t            = FKModel<opts>::Patch_t;
    auto const n_ions        = model.species.ions.size();
    auto constexpr ion_cells = !core::SlotCelledParticles_c<typename Patch_t::IonParticles_t>;
    auto constexpr electron_cells
        = !core::SlotCelledParticles_c<typename Patch_t::ElectronParticles_t>;
    for (std::size_t i = 0; i < model.population_names.size(); ++i)
    {
        auto const& pop = model.population_names[i];
        names.push_back(pop + "_domain");
        if (!(i < n_ions ? ion_cells : electron_cells)) // after its columns: their cells
            names.push_back(pop + "_domain_counts");
    }
    return names;
}

template<auto opts>
void restart_writing(FKModel<opts> const&, auto& ld, bool const writing)
{
    for (auto& patch : ld.data)
        patch->for_each_species([&](auto& species) {
            using Particles_t = std::remove_cvref_t<decltype(species)>::Particles_t;
            if constexpr (core::is_chunked(Particles_t::layout_mode))
                for (auto& pop : species.populations)
                    writing ? pop.domainParticles().compact() : pop.domainParticles().sort();
        });
}

template<auto opts>
void restart_loaded(FKModel<opts> const&, FKLevel<opts> level)
{
    level.per_patch([](auto& patch) {
        patch.for_each_species([](auto& species) {
            for (auto& pop : species.populations)
            {
                auto& domain = pop.domainParticles();
                if constexpr (requires { domain.remap(); })
                    domain.remap();
                if constexpr (core::SlotCelledParticles_c<decltype(domain)>)
                    domain.adopt_counts();
                if constexpr (requires { domain.compact(); }) // chunked
                    domain.sort();                            // the gaps as at initialization
            }
        });
    });
    level.fill_ghosts(Keys::B);
    level.fill_ghosts(Keys::E);
    level_moments(level);
}

} // namespace plamn::solver::fully_kinetic

#endif // PLAMN_SOLVER_FULLY_KINETIC_RESTARTS_HPP
