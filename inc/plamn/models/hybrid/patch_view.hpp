#ifndef PLAMN_MODELS_HYBRID_PATCH_VIEW_HPP
#define PLAMN_MODELS_HYBRID_PATCH_VIEW_HPP

// a hybrid patch's state as views, apart from the grids that hold it (HybridPatch): what code
// outside the solver reads (diagnostics, python); valid while the patch is there

#include "plamn/core/data/electromag/electromag.hpp"

#include "damn/core/def.hpp"

#include <optional>
#include <string>
#include <vector>

namespace plamn::models
{
template<typename VecField>
struct HybridPatchView
{
    using vecfield_type = VecField;
    using field_type    = VecField::field_type;

    struct Population
    {
        std::string name;
        field_type density, charge_density;
        VecField flux;
    };

    core::basic::Electromag<VecField> em;
    field_type mass_density, charge_density;
    VecField bulk_velocity, charge_flux;
    std::vector<Population> populations;
    std::optional<VecField> external_B; // B0, with an external field
};

template<typename Patch>
MKN_KUL_FN_SIG_RET auto view(Patch& patch)
{
    using View = HybridPatchView<typename Patch::VecField_t>;
    View v{{patch.em.E, patch.em.B},
           patch.ions.massDensity(),
           patch.ions.chargeDensity(),
           patch.ions.velocity(),
           patch.ions.chargeFlux(),
           {},
           {}};
    for (auto& pop : patch.ions)
        v.populations.push_back(
            {pop.name(), pop.particleDensity(), pop.chargeDensity(), pop.flux()});
    if (patch.external_B)
        v.external_B.emplace(*patch.external_B);
    return v;
}
} // namespace plamn::models

#endif // PLAMN_MODELS_HYBRID_PATCH_VIEW_HPP
