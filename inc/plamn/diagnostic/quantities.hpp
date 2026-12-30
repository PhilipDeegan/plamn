#ifndef PLAMN_DIAGNOSTIC_QUANTITIES_HPP
#define PLAMN_DIAGNOSTIC_QUANTITIES_HPP

// a diagnostic quantity's fields on a patch, whatever the format; components in file order

#include "damn/core/def.hpp"

#include <cstddef>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace plamn::diagnostic
{
// a quantity's fields in a patch's view (models::HybridPatchView), components in file order
//  (x y z; xx xy xz yy yz zz); the pointers into the view
template<typename View>
using Accessor = std::function<std::vector<typename View::field_type const*>(View const&)>;

template<typename View>
MKN_KUL_FN_SIG_RET std::map<std::string, Accessor<View>>
hybrid_quantities(std::vector<std::string> const& population_names)
{
    using Field    = View::field_type;
    using Fields   = std::vector<Field const*>;
    auto const vec = [](auto const& vf) { return Fields{&vf[0], &vf[1], &vf[2]}; };
    std::map<std::string, Accessor<View>> q;
    q["/EM_B"]  = [=](View const& v) { return vec(v.em.B); };
    q["/EM_E"]  = [=](View const& v) { return vec(v.em.E); };
    q["/EM_B0"] = [=](View const& v) {
        if (!v.external_B)
            throw std::runtime_error("plamn diagnostics: EM_B0 without an external field");
        return vec(*v.external_B);
    };
    q["/ions/charge_density"] = [](View const& v) { return Fields{&v.charge_density}; };
    q["/ions/mass_density"]   = [](View const& v) { return Fields{&v.mass_density}; };
    q["/ions/bulkVelocity"]   = [=](View const& v) { return vec(v.bulk_velocity); };
    q["/ions/charge_flux"]    = [=](View const& v) { return vec(v.charge_flux); };
    for (std::size_t i = 0; i < population_names.size(); ++i)
    {
        auto const pop      = "/ions/pop/" + population_names[i];
        q[pop + "/density"] = [i](View const& v) { return Fields{&v.populations[i].density}; };
        q[pop + "/charge_density"]
            = [i](View const& v) { return Fields{&v.populations[i].charge_density}; };
        q[pop + "/flux"] = [i, vec](View const& v) { return vec(v.populations[i].flux); };
    }
    return q;
}

// quantity -> its grids on an MHD patch (models::MHDPatch), its advanced state's (/mhd/...,
//  B and E as the electromag's). V and P: as the patch has them, the writer converts the
//  conservative state to them first. The quantities a hybrid level has too, under its names, so one
//  diagnostic spans a coupled hierarchy: B, E, the ions' mass density (rho) and bulk velocity (V)
template<typename Patch>
MKN_KUL_FN_SIG_RET std::map<std::string, Accessor<Patch>> mhd_quantities()
{
    using Fields = std::vector<typename Patch::field_type const*>;
    // std::addressof: Grid overloads operator&
    auto const vec = [](auto const& vf) {
        return Fields{std::addressof(vf.grids[0]), std::addressof(vf.grids[1]),
                      std::addressof(vf.grids[2])};
    };
    std::map<std::string, Accessor<Patch>> q;
    q["/mhd/rho"]  = [](Patch const& p) { return Fields{std::addressof(p.states[0].rho)}; };
    q["/mhd/rhoV"] = [=](Patch const& p) { return vec(p.states[0].rhoV); };
    q["/mhd/Etot"] = [](Patch const& p) { return Fields{std::addressof(p.states[0].Etot)}; };
    q["/mhd/V"]    = [=](Patch const& p) { return vec(p.states[0].V); };
    q["/mhd/P"]    = [](Patch const& p) { return Fields{std::addressof(p.states[0].P)}; };
    q["/EM_B"]     = [=](Patch const& p) { return vec(p.states[0].B); };
    q["/EM_E"]     = [=](Patch const& p) { return vec(p.E); };
    q["/EM_B0"]    = [=](Patch const& p) {
        if (!p.external_B)
            throw std::runtime_error("plamn diagnostics: EM_B0 without an external field");
        return vec(*p.external_B);
    };
    q["/ions/mass_density"] = q["/mhd/rho"];
    q["/ions/bulkVelocity"] = q["/mhd/V"];
    return q;
}

// quantity -> its grids on a fully kinetic patch (models::FKPatch): B, E, each species' totals
//  (/ions/..., /electrons/...) and every population's moments (/ions/pop/<name>/..., the
//  electrons' too, as the input's populations are named)
template<typename Patch>
MKN_KUL_FN_SIG_RET std::map<std::string, Accessor<Patch>>
fk_quantities(std::vector<std::string> const& ion_populations,
              std::vector<std::string> const& electron_populations)
{
    using Fields   = std::vector<typename Patch::field_type const*>;
    auto const vec = [](auto const& vf) {
        return Fields{std::addressof(vf[0]), std::addressof(vf[1]), std::addressof(vf[2])};
    };
    std::map<std::string, Accessor<Patch>> q;
    q["/EM_B"]  = [=](Patch const& p) { return vec(p.em.B); };
    q["/EM_E"]  = [=](Patch const& p) { return vec(p.em.E); };
    q["/EM_B0"] = [=](Patch const& p) {
        if (!p.external_B)
            throw std::runtime_error("plamn diagnostics: EM_B0 without an external field");
        return vec(*p.external_B);
    };
    auto const totals = [&](std::string const& path, auto const of) {
        q[path + "/charge_density"]
            = [=](Patch const& p) { return Fields{&of(p).populations.chargeDensity()}; };
        q[path + "/mass_density"]
            = [=](Patch const& p) { return Fields{&of(p).populations.massDensity()}; };
        q[path + "/bulkVelocity"]
            = [=](Patch const& p) { return vec(of(p).populations.velocity()); };
        q[path + "/charge_flux"]
            = [=](Patch const& p) { return vec(of(p).populations.chargeFlux()); };
    };
    auto const populations = [&](std::vector<std::string> const& names, auto const of) {
        for (std::size_t i = 0; i < names.size(); ++i)
        {
            auto const pop      = "/ions/pop/" + names[i];
            q[pop + "/density"] = [=](Patch const& p) {
                return Fields{&of(p).populations.population(i).particleDensity()};
            };
            q[pop + "/charge_density"] = [=](Patch const& p) {
                return Fields{&of(p).populations.population(i).chargeDensity()};
            };
            q[pop + "/flux"]
                = [=](Patch const& p) { return vec(of(p).populations.population(i).flux()); };
        }
    };
    auto const ions      = [](Patch const& p) -> auto const& { return p.ions; };
    auto const electrons = [](Patch const& p) -> auto const& { return p.electrons; };
    totals("/ions", ions);
    totals("/electrons", electrons);
    populations(ion_populations, ions);
    populations(electron_populations, electrons);
    return q;
}

template<typename View>
MKN_KUL_FN_SIG_RET Accessor<View> const&
quantity_for(std::map<std::string, Accessor<View>> const& quantities, std::string const& quantity)
{
    auto const it = quantities.find(quantity);
    if (it == quantities.end())
        throw std::runtime_error("plamn diagnostics: unsupported quantity " + quantity);
    return it->second;
}


} // namespace plamn::diagnostic

#endif // PLAMN_DIAGNOSTIC_QUANTITIES_HPP
