#ifndef PLAMN_MODELS_HYBRID_SETS_HPP
#define PLAMN_MODELS_HYBRID_SETS_HPP

// a hybrid level's scalar fields in sets, by what a regrid does with them:
//  doc/models/level_sets.md

#include "plamn/core/data/electrons/closures.hpp"
#include "plamn/core/data/tensorfield/tensorfield.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"
#include "plamn/core/utilities/variants.hpp"
#include "plamn/models/level_sets.hpp"
#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <string>
#include <variant>
#include <vector>

namespace plamn::models::hybrid
{
using Scalar  = core::HybridQuantity::Scalar;
using HybridQ = core::HybridQuantity;
using Set     = SetSpec<Scalar>;

// the sets of a hybrid model's patches: the populations' names, the electrons' closure
MKN_KUL_FN_SIG_RET inline std::vector<Set> sets(std::vector<std::string> const& populations,
                                                core::hybrid::ElectronClosure const& closure)
{
    std::vector<Set> out;

    // the state a step starts from
    out.push_back(
        Set{"em", OnRegrid::move}.vector("EM_B", HybridQ::B()).vector("EM_E", HybridQ::E()));

    // a step's own: predictor, average, J; the step's start (prepare_step, after a regrid too)
    out.push_back(Set{"em_step", OnRegrid::remap}
                      .vector("EMPred_B", HybridQ::B())
                      .vector("EMPred_E", HybridQ::E())
                      .vector("EMAvg_B", HybridQ::B())
                      .vector("EMAvg_E", HybridQ::E())
                      .vector("J", HybridQ::J())
                      .vector("EM_B_old", HybridQ::B())
                      .vector("EM_E_old", HybridQ::E()));

    // E summed over a coarser step's substeps for the reflux: moved until shown otherwise
    out.push_back(Set{"flux_sum", OnRegrid::move}.vector("EM_fluxSum_E", HybridQ::E()));

    // the ion totals: deposited and coarsened again after a regrid (rebuild_moments_)
    out.push_back(Set{"ion_moments", OnRegrid::remap}
                      .scalar("ions_charge_density", Scalar::rho)
                      .scalar("ions_mass_density", Scalar::rho)
                      .vector("ions_bulk_velocity", HybridQ::V())
                      .vector("ions_charge_flux", HybridQ::V()));

    // each population's moments: deposited again from its particles (refined_moments)
    for (auto const& pop : populations)
        out.push_back(Set{"pop_" + pop, OnRegrid::remap}
                          .scalar(pop + "_density", Scalar::rho)
                          .scalar(pop + "_charge_density", Scalar::rho)
                          .vector(pop + "_flux", HybridQ::V()));

    // the electrons: Ve from the ions and J each step; Pe the closure's state when its next step
    //  reads it first (electron_restart_names), else set each step
    auto const state = core::hybrid::electron_restart_names(closure);
    auto const moved
        = [&](std::string const& name) { return std::ranges::find(state, name) != state.end(); };
    out.push_back(Set{"electrons", OnRegrid::remap}.vector("Ve", HybridQ::V()));
    out.push_back(
        Set{"Pe", moved("Pe") ? OnRegrid::move : OnRegrid::remap}.scalar("Pe", Scalar::P));

    // the closure's own fields, set within a step from Pe
    Set own{"electron_closure", OnRegrid::remap};
    for (auto const& field : core::hybrid::electron_fields(closure))
        std::visit(core::overloads{[&](core::hybrid::ScalarFieldDescriptor const& f) {
                                       own.scalar(f.name, f.qty);
                                   },
                                   [&](core::hybrid::VectorFieldDescriptor const& f) {
                                       own.vector(f.name, HybridQ::componentsQuantities(f.qty));
                                   },
                                   [&](core::hybrid::TensorFieldDescriptor const& f) {
                                       auto const names
                                           = core::detail::tensor_field_names<2>(f.name);
                                       auto const qtys = HybridQ::componentsQuantities(f.qty);
                                       for (std::size_t i = 0; i < names.size(); ++i)
                                           own.scalar(names[i], qtys[i]);
                                   }},
                   field);
    if (!own.fields.empty())
        out.push_back(own);

    return out;
}

} // namespace plamn::models::hybrid

#endif // PLAMN_MODELS_HYBRID_SETS_HPP
