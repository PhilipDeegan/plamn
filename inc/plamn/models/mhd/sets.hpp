#ifndef PLAMN_MODELS_MHD_SETS_HPP
#define PLAMN_MODELS_MHD_SETS_HPP

// the sets of an MHD model's patches (models/level_sets.hpp): doc/models/level_sets.md

#include "plamn/core/def.hpp"
#include "plamn/core/models/quantities/mhd_quantities.hpp"

#include "plamn/models/set_spec.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace plamn::models::mhd
{
using Scalar = core::MHDQuantity::Scalar;
using Vector = core::MHDQuantity::Vector;
using Set    = SetSpec<Scalar>;

// a state's names: pyphare's for the advanced one, _s<s> after the others'
MKN_KUL_FN_SIG_RET inline std::string state_name(std::string const& name, std::size_t const s)
{
    return s == 0 ? name : name + "_s" + std::to_string(s);
}

namespace detail
{
    MKN_KUL_FN_SIG_RET inline auto qtys(Vector const v)
    {
        return core::MHDQuantity::componentsQuantities(v);
    }

    // a face direction's scalar and vector flux quantities, x y z
    inline constexpr std::array<char const*, 3> axes{"x", "y", "z"};
    inline constexpr std::array<Scalar, 3> scalar_fluxes{Scalar::ScalarFlux_x, Scalar::ScalarFlux_y,
                                                         Scalar::ScalarFlux_z};
    inline constexpr std::array<Vector, 3> vector_fluxes{Vector::VecFlux_x, Vector::VecFlux_y,
                                                         Vector::VecFlux_z};

    // a state's fields, names from name(field)
    inline Set& state(Set& set, auto&& name)
    {
        return set.scalar(name("rho"), Scalar::rho)
            .vector(name("rhoV"), qtys(Vector::rhoV))
            .vector(name("B"), qtys(Vector::B))
            .scalar(name("Etot"), Scalar::Etot)
            .vector(name("V"), qtys(Vector::V))
            .scalar(name("P"), Scalar::P);
    }

    // the face fluxes F_rho_<tag>, F_rhoV_<tag>, F_Etot_<tag>, tag prefix + the axis
    inline Set& fluxes(Set& set, std::string const& prefix)
    {
        for (std::size_t d = 0; d < 3; ++d)
        {
            auto const tag = prefix + axes[d];
            set.scalar("F_rho_" + tag, scalar_fluxes[d])
                .vector("F_rhoV_" + tag, qtys(vector_fluxes[d]))
                .scalar("F_Etot_" + tag, scalar_fluxes[d]);
        }
        return set;
    }
} // namespace detail

// the sets of an MHD patch with n_states states: what a regrid moves as its resources do
//  (models/mhd/resources.hpp), a step's own remapped; under_hybrid: the finest MHD level's, a
//  hybrid level over it; external: the input's external field
MKN_KUL_FN_SIG_RET inline std::vector<Set> sets(std::size_t const n_states, bool const hall,
                                                bool const under_hybrid         = false,
                                                ExternalFieldSet const external = {})
{
    using detail::qtys;
    std::vector<Set> out;

    for (std::size_t s = 0; s < n_states; ++s)
    {
        Set set{"mhd_state_" + std::to_string(s), OnRegrid::move};
        out.push_back(detail::state(set, [&](auto const& n) { return state_name(n, s); }));
    }
    {
        Set set{"mhd_old", OnRegrid::move};
        out.push_back(detail::state(set, [](auto const& n) { return std::string{n} + "_old"; }));
    }
    out.push_back(Set{"mhd_E", OnRegrid::move}
                      .vector("E", qtys(Vector::E))
                      .vector("butcherE", qtys(Vector::E)));

    {
        Set set{"mhd_butcher", OnRegrid::move};
        out.push_back(detail::fluxes(set, "butcher_"));
    }
    {
        Set set{"mhd_flux_sum", OnRegrid::move};
        out.push_back(detail::fluxes(set, "sum_").vector("E_sum", qtys(Vector::E)));
    }

    {
        Set set{"mhd_fluxes", OnRegrid::remap};
        out.push_back(detail::fluxes(set, ""));
    }
    {
        Set set{"mhd_ct", OnRegrid::remap};
        for (std::size_t d = 0; d < 3; ++d)
        {
            std::string const axis = detail::axes[d];
            auto const sf          = detail::scalar_fluxes[d];
            set.vector("ct_vt_" + axis, qtys(detail::vector_fluxes[d]))
                .scalar("ct_aL_" + axis, sf)
                .scalar("ct_aR_" + axis, sf)
                .scalar("ct_dL_" + axis, sf)
                .scalar("ct_dR_" + axis, sf);
        }
        out.push_back(set);
    }
    out.push_back(Set{"mhd_dissipation", OnRegrid::remap}
                      .vector("J", qtys(Vector::J))
                      .vector("E_diss", qtys(Vector::E)));
    if (hall)
    {
        Set set{"mhd_hall_ct", OnRegrid::remap};
        for (std::size_t d = 0; d < 3; ++d)
        {
            std::string const axis = detail::axes[d];
            set.vector("ct_jt_" + axis, qtys(detail::vector_fluxes[d]))
                .scalar("ct_rhot_" + axis, detail::scalar_fluxes[d]);
        }
        out.push_back(set);
    }
    add_external_field(out, external, qtys(Vector::B));
    // the coupling's E at the step's start: moved, as the patch's resources do
    if (under_hybrid)
        out.push_back(Set{"mhd_coupling", OnRegrid::move}.vector("E_old", qtys(Vector::E)));
    return out;
}

} // namespace plamn::models::mhd

#endif // PLAMN_MODELS_MHD_SETS_HPP
