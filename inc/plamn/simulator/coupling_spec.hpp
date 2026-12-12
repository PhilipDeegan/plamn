#ifndef PLAMN_SIMULATOR_COUPLING_SPEC_HPP
#define PLAMN_SIMULATOR_COUPLING_SPEC_HPP

// what a model boundary feeds back (the hybrid level over an MHD level into it), as pieces picked
//  per context: doc/simulator/coupling.md, #238

#include "plamn/initializer/data_provider.hpp"

#include "damn/core/def.hpp"

#include "dict.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace plamn::simulator::coupling
{
enum class Feedback : std::uint8_t { none, sync, reflux, sync_and_reflux };
// where the reflux acts (the sync always covers every cell under the hybrid level): the level's
//  border faces / edges, a band of band_cells coarse cells along it, the whole level
enum class Area : std::uint8_t { boundary, band, level };
enum class Reflux : std::uint8_t { redo_step, band_correction };
// the ions' pressure as MHD gets it, P = Pi + Pe: trace, Pi = tr(M - rho V V) / 3; tensor, the
//  full tensor where it enters a flux (a sync's scalar: the trace's); three_halves, the thermal
//  energy tr(M - rho V V) / 2 + Pe / (gamma - 1) (the trace's at gamma 5 / 3)
enum class Pressure : std::uint8_t { trace, tensor, three_halves };
enum class MassFlux : std::uint8_t { moments, particle_crossings };
enum class Momentum : std::uint8_t { with_pe, without_pe };
enum class Energy : std::uint8_t { none, poynting_enthalpy };
// the hybrid's fluxes summed per substep (E is always its substep's average): its moments at the
//  substep's end, or the mean of its start's and end's
enum class Timing : std::uint8_t { end_of_substep, substep_average };

// one context's pieces; the input's simulation/AMR/coupling/<field> (strings, band_cells an int)
//  over these defaults
struct Spec
{
    Feedback feedback      = Feedback::none;
    Area area              = Area::boundary;
    std::size_t band_cells = 1; // Area::band's width, coarse cells
    Reflux reflux          = Reflux::redo_step;
    Pressure pressure      = Pressure::trace;
    MassFlux mass          = MassFlux::moments;
    Momentum momentum      = Momentum::with_pe;
    Energy energy          = Energy::poynting_enthalpy;
    Timing timing          = Timing::end_of_substep;
};

// sim: the input's "simulation" dict
MKN_KUL_FN_SIG_RET inline Spec spec_from(initializer::Dict const& sim);

MKN_KUL_FN_SIG_RET constexpr bool syncs(Spec const& spec)
{
    return spec.feedback == Feedback::sync or spec.feedback == Feedback::sync_and_reflux;
}
MKN_KUL_FN_SIG_RET constexpr bool refluxes(Spec const& spec)
{
    return spec.feedback == Feedback::reflux or spec.feedback == Feedback::sync_and_reflux;
}

} // namespace plamn::simulator::coupling


namespace plamn::simulator::coupling::detail
{
template<typename E, std::size_t N>
MKN_KUL_FN_SIG_RET E pick(initializer::Dict const& coupling, std::string const& key,
                          std::array<std::pair<char const*, E>, N> const& names, E const fallback)
{
    if (!coupling.contains(key))
        return fallback;
    auto const value = coupling[key].template to<std::string>();
    std::string known;
    for (auto const& [name, e] : names)
    {
        if (value == name)
            return e;
        known += std::string{known.empty() ? "" : ", "} + name;
    }
    throw std::runtime_error("plamn: AMR/coupling/" + key + " " + value + ": one of " + known);
}
} // namespace plamn::simulator::coupling::detail


namespace plamn::simulator::coupling
{
inline Spec spec_from(initializer::Dict const& sim)
{
    Spec spec;
    if (!sim.contains("AMR") or !sim["AMR"].contains("coupling"))
        return spec;
    auto const& c = sim["AMR"]["coupling"];
    using detail::pick;
    using P       = std::pair<char const*, Feedback>;
    spec.feedback = pick(c, "feedback",
                         std::array{P{"none", Feedback::none}, P{"sync", Feedback::sync},
                                    P{"reflux", Feedback::reflux},
                                    P{"sync_and_reflux", Feedback::sync_and_reflux}},
                         spec.feedback);
    spec.area     = pick(c, "area",
                         std::array{std::pair{"boundary", Area::boundary},
                                    std::pair{"band", Area::band}, std::pair{"level", Area::level}},
                         spec.area);
    if (c.contains("band_cells"))
    {
        auto const n = c["band_cells"].template to<int>();
        if (n < 1)
            throw std::runtime_error("plamn: AMR/coupling/band_cells " + std::to_string(n)
                                     + ": at least 1");
        spec.band_cells = static_cast<std::size_t>(n);
    }
    spec.reflux   = pick(c, "reflux",
                         std::array{std::pair{"redo_step", Reflux::redo_step},
                                    std::pair{"band_correction", Reflux::band_correction}},
                         spec.reflux);
    spec.pressure = pick(c, "pressure",
                         std::array{std::pair{"trace", Pressure::trace},
                                    std::pair{"tensor", Pressure::tensor},
                                    std::pair{"three_halves", Pressure::three_halves}},
                         spec.pressure);
    spec.mass     = pick(c, "mass",
                         std::array{std::pair{"moments", MassFlux::moments},
                                    std::pair{"particle_crossings", MassFlux::particle_crossings}},
                         spec.mass);
    spec.momentum = pick(c, "momentum",
                         std::array{std::pair{"with_pe", Momentum::with_pe},
                                    std::pair{"without_pe", Momentum::without_pe}},
                         spec.momentum);
    spec.energy   = pick(c, "energy",
                         std::array{std::pair{"none", Energy::none},
                                    std::pair{"poynting_enthalpy", Energy::poynting_enthalpy}},
                         spec.energy);
    spec.timing   = pick(c, "timing",
                         std::array{std::pair{"end_of_substep", Timing::end_of_substep},
                                    std::pair{"substep_average", Timing::substep_average}},
                         spec.timing);
    if (spec.area == Area::band) // nothing reads band_cells yet
        throw std::runtime_error("plamn: AMR/coupling/area band: not yet (#238)");
    if (refluxes(spec))
    {
        auto const no = [](std::string const& what) {
            throw std::runtime_error("plamn: AMR/coupling reflux: no " + what + " yet (#238)");
        };
        if (spec.reflux != Reflux::redo_step)
            no("band_correction");
        if (spec.mass != MassFlux::moments)
            no("particle_crossings");
        if (spec.timing != Timing::end_of_substep)
            no("substep_average");
    }

    return spec;
}
} // namespace plamn::simulator::coupling

#endif // PLAMN_SIMULATOR_COUPLING_SPEC_HPP
