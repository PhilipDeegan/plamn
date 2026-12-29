#ifndef PLAMN_SOLVER_HYBRID_MODEL_HPP
#define PLAMN_SOLVER_HYBRID_MODEL_HPP

// the hybrid model of a simulation: its patch data per level number, for the levels it is active
//  on (the hierarchy's geometry, neighbours and maps between levels are the simulator's, shared
//  by the models). Empty if the build does not enable it

#include "plamn/core/data/electrons/closures.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"
#include "plamn/core/numerics/ohm/ohm.hpp"

#include "plamn/amr/particle_access.hpp" // IWYU pragma: keep (a member's type)
#include "plamn/amr/split/split.hpp"     // IWYU pragma: keep (the Splitter specializations)
#include "plamn/amr/split/splitter.hpp"

#include "plamn/models/hybrid/patch.hpp"
#include "plamn/models/hybrid/patch_view.hpp"
#include "plamn/models/hybrid/resources.hpp" // IWYU pragma: keep (ADL: for_each_resource)

#include "plamn/diagnostic/quantities.hpp"

#include "plamn/solver/computed.hpp"
#include "plamn/solver/hybrid/level_boxings.hpp" // IWYU pragma: keep (a member's type)
#include "plamn/solver/model_def.hpp"

#include "damn/amr/field_access.hpp" // IWYU pragma: keep (a member's type)
#include "damn/amr/level_data.hpp"
#include "damn/amr/neighbours.hpp" // IWYU pragma: keep (a member's type)
#include "damn/core/def/constants.hpp"

#include <cstddef>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>



namespace plamn::solver
{
template<auto opts, bool enabled = has_hybrid_v<opts>>
struct HybridModel
{
};

template<auto opts>
struct HybridModel<opts, true>
{
    using Patch_t     = models::HybridPatch<opts>;
    using LevelData_t = damn::amr::LevelData<opts.dimension, std::unique_ptr<Patch_t>>;
    using Splitter_t  = amr::Splitter<damn::core::DimConst<opts.dimension>,
                                      damn::core::InterpConst<opts.interp_order>,
                                      amr::RefinedParticlesConst<opts.nbRefinedPart>>;

    std::map<int, LevelData_t> levels;
    // what moves together between patches, by key (the transfers' hierarchy/transfers.hpp)
    std::map<std::string, std::vector<damn::amr::ResourcePair>> resources{};
    // damn's field copies by accessors, per resource key: resolved once
    std::map<std::string, std::vector<damn::amr::FieldAccess<Patch_t::field_ghost_width>>>
        field_access{};
    std::optional<core::OhmInfo> ohm; // from the input, at setup
    // the electrons' pressure closure, from the input at setup
    std::optional<core::hybrid::ElectronClosure> electron_closure;
    std::vector<std::string> population_names{};
    // the particle schedules' pairs and accessors, from population_names
    std::optional<amr::ParticleRoutes<Patch_t>> particle_routes{};
    // per level, what its push needs of its decomposition, kept until a regrid / rebalance
    std::map<int, LevelBoxings<typename Patch_t::Boxing_t, opts.alloc_mode>> level_boxings{};
    using Grid_t     = Patch_t::Grid_t;
    using Computed_t = Computed<Patch_t, Grid_t, core::HybridQuantity::Scalar>;
    std::map<std::string, Computed_t> computed{}; // by key
    // the computed quantities asked for so far: their scratch grids on every patch, the others
    //  on none. The diagnostics' at setup, any other at its first compute (collective)
    std::set<std::string> requested{};
    using View_t = decltype(models::view(std::declval<Patch_t&>()));  // what diagnostics read
    std::map<std::string, diagnostic::Accessor<View_t>> quantities{}; // diagnostics' fields

    // the levels from n on gone
    void truncate(std::size_t const n)
    {
        levels.erase(levels.lower_bound(static_cast<int>(n)), levels.end());
    }
};

} // namespace plamn::solver

#endif // PLAMN_SOLVER_HYBRID_MODEL_HPP
