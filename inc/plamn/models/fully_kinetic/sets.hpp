#ifndef PLAMN_MODELS_FULLY_KINETIC_SETS_HPP
#define PLAMN_MODELS_FULLY_KINETIC_SETS_HPP

// a fully kinetic level's scalar fields in sets, by what a regrid does with them:
//  doc/models/fully_kinetic/patch.md

#include "plamn/core/models/quantities/hybrid_quantities.hpp"

#include "plamn/models/external_field_set.hpp"

#include "damn/amr/set_spec.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <initializer_list>
#include <string>
#include <vector>

namespace plamn::models::fully_kinetic
{
using Scalar  = core::HybridQuantity::Scalar;
using HybridQ = core::HybridQuantity;
using Set     = damn::amr::SetSpec<Scalar>;

// a species' totals' names: species_charge_density ... (ions, electrons)
MKN_KUL_FN_SIG_RET inline std::string totals_name(std::string const& species,
                                                  std::string const& total)
{
    return species + "_" + total;
}

// the sets of a fully kinetic model's patches: its populations' names (ions and electrons), the
//  input's external field
MKN_KUL_FN_SIG_RET inline std::vector<Set> sets(std::vector<std::string> const& populations,
                                                ExternalFieldSet const external = {})
{
    std::vector<Set> out;

    // the state a step starts from: B^n, E^{n-1/2}
    out.push_back(Set{"em", damn::amr::OnRegrid::move}
                      .vector("EM_B", HybridQ::B())
                      .vector("EM_E", HybridQ::E()));

    // a step's own: B^{n+1/2} the push reads, J^n, rho^{n-1/2}
    out.push_back(Set{"fk_step", damn::amr::OnRegrid::remap}
                      .vector("EM_B_half", HybridQ::B())
                      .vector("J", HybridQ::J())
                      .scalar("rho", Scalar::rho));

    // each species' totals: deposited for the diagnostics
    for (auto const* species : {"ions", "electrons"})
        out.push_back(Set{std::string{species} + "_moments", damn::amr::OnRegrid::remap}
                          .scalar(totals_name(species, "charge_density"), Scalar::rho)
                          .scalar(totals_name(species, "mass_density"), Scalar::rho)
                          .vector(totals_name(species, "bulk_velocity"), HybridQ::V())
                          .vector(totals_name(species, "charge_flux"), HybridQ::V()));

    // each population's moments: deposited for the diagnostics
    for (auto const& pop : populations)
        out.push_back(Set{"pop_" + pop, damn::amr::OnRegrid::remap}
                          .scalar(pop + "_density", Scalar::rho)
                          .scalar(pop + "_charge_density", Scalar::rho)
                          .vector(pop + "_flux", HybridQ::V()));

    add_external_field(out, external, HybridQ::B());
    return out;
}

} // namespace plamn::models::fully_kinetic

#endif // PLAMN_MODELS_FULLY_KINETIC_SETS_HPP
