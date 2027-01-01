#ifndef PLAMN_SOLVER_FULLY_KINETIC_MODEL_HPP
#define PLAMN_SOLVER_FULLY_KINETIC_MODEL_HPP

// the fully kinetic model of a simulation: its patch data per level number (the hierarchy's
//  geometry, neighbours and maps between levels are the simulator's). Empty if the build does not
//  enable it: doc/solver/fully_kinetic/model.md

#include "plamn/models/fully_kinetic/patch.hpp"
#include "plamn/models/fully_kinetic/resources.hpp" // IWYU pragma: keep (ADL: for_each_resource)

#include "plamn/diagnostic/quantities.hpp"

#include "plamn/solver/fully_kinetic/particle_routes.hpp" // IWYU pragma: keep (a member's type)
#include "plamn/solver/model_def.hpp"

#include "plamn/input/fully_kinetic.hpp"
#include "plamn/input/population.hpp"
#include "plamn/input/simulation.hpp"

#include "damn/amr/field_access.hpp" // IWYU pragma: keep (a member's type)
#include "damn/amr/level_data.hpp"
#include "damn/amr/neighbours.hpp" // IWYU pragma: keep (a member's type)

#include <cstddef>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace plamn::solver
{
template<auto opts, bool enabled = has_fk_v<opts>>
struct FKModel
{
};

template<auto opts>
struct FKModel<opts, true>
{
    using Patch_t     = models::FKPatch<opts>;
    using LevelData_t = damn::amr::LevelData<opts.dimension, std::unique_ptr<Patch_t>>;

    std::map<int, LevelData_t> levels;
    // what moves together between patches, by key (the transfers' hierarchy/transfers.hpp)
    std::map<std::string, std::vector<damn::amr::ResourcePair>> resources{};
    // damn's field copies by accessors, per resource key: resolved once
    std::map<std::string, std::vector<damn::amr::FieldAccess<Patch_t::field_ghost_width>>>
        field_access{};
    input::FullyKinetic input{}; // from the input, at setup
    // the input's populations by species, outliving the patches (their populations' input)
    models::FKSpecies species{};
    std::vector<std::string> population_names{}; // the ions', then the electrons'
    std::map<std::string, diagnostic::Accessor<Patch_t>> quantities{}; // diagnostics' fields
    // the leaving particles' copies, per species (at setup)
    std::optional<fully_kinetic::ParticleRoutes<Patch_t>> particle_routes{};

    // the model from the input: its own and its populations
    static FKModel from(input::Simulation const& sim);

    // the levels from n on gone
    void truncate(std::size_t const n)
    {
        levels.erase(levels.lower_bound(static_cast<int>(n)), levels.end());
    }
};

template<auto opts>
FKModel<opts, true> FKModel<opts, true>::from(input::Simulation const& sim)
{
    if (!sim.fully_kinetic)
        throw std::runtime_error("plamn: the fully kinetic model without its input");
    input::check(*sim.fully_kinetic);
    FKModel model;
    model.input            = *sim.fully_kinetic;
    model.species          = models::FKSpecies::of(sim.ions);
    model.population_names = model.species.names();
    return model;
}

} // namespace plamn::solver

#endif // PLAMN_SOLVER_FULLY_KINETIC_MODEL_HPP
