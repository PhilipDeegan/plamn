#ifndef PLAMN_SOLVER_FULLY_KINETIC_RESTARTS_HPP
#define PLAMN_SOLVER_FULLY_KINETIC_RESTARTS_HPP

// what a restart holds of a fully kinetic level: B^n, E^{n-1/2} and every species' domain
//  particles (x^n, v^{n-1/2}); the step's other fields it recomputes

#include "plamn/solver/fully_kinetic/level.hpp"
#include "plamn/solver/fully_kinetic/level_steps.hpp"
#include "plamn/solver/fully_kinetic/model.hpp"
#include "plamn/solver/fully_kinetic/moments.hpp"

#include "damn/core/def.hpp"

#include <initializer_list>
#include <string>
#include <vector>

namespace plamn::solver::fully_kinetic
{
template<auto opts>
MKN_KUL_FN_SIG_RET std::vector<std::string> restart_names(FKModel<opts> const& model);
// a loaded level's field ghosts, from the patches owning them, and its moments (not stored)
template<auto opts>
void restart_loaded(FKModel<opts> const& model, FKLevel<opts> level);



template<auto opts>
MKN_KUL_FN_SIG_RET std::vector<std::string> restart_names(FKModel<opts> const& model)
{
    std::vector<std::string> names;
    for (auto const* em : {"EM_B", "EM_E"})
        for (auto const* c : {"_x", "_y", "_z"})
            names.push_back(std::string{em} + c);
    for (auto const& pop : model.population_names)
        names.push_back(pop + "_domain");
    return names;
}

template<auto opts>
void restart_loaded(FKModel<opts> const&, FKLevel<opts> level)
{
    level.fill_ghosts(Keys::B);
    level.fill_ghosts(Keys::E);
    level_moments(level);
}

} // namespace plamn::solver::fully_kinetic

#endif // PLAMN_SOLVER_FULLY_KINETIC_RESTARTS_HPP
