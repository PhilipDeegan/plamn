#ifndef PLAMN_INPUT_DICT_MHD_HPP
#define PLAMN_INPUT_DICT_MHD_HPP

#include "plamn/core/models/options/mhd_options_def.hpp"

#include "plamn/input/def.hpp"
#include "plamn/input/dict/reader.hpp"
#include "plamn/input/mhd.hpp"
#include "plamn/input/ohm.hpp"
#include "plamn/input/population.hpp"
#include "plamn/input/simulation.hpp"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <string>
#include <type_traits>

// the MHD model's input from simulation/algo (input/dict/reader.hpp)
namespace plamn::input::dict
{
// none without algo/fv_method nor algo/time_integrator_type (no MHD level); time_integrator_type
//  and hyper_mode: their enums' values (pyphare's add_enum_int). pyphare writes gamma, the
//  resistivities and hyper_mode again for the other MHD operators: the same, or refused
std::optional<Mhd> mhd(Reader& r);

// the MHD levels' initial state from simulation/mhd_state/{density, velocity, magnetic,
//  pressure}/initializer, the vectors' {x,y,z}_component; its name the model's
MhdState mhd_state(Reader& r);

} // namespace plamn::input::dict


namespace plamn::input::dict
{

inline std::optional<Mhd> mhd(Reader& r)
{
    std::string const a  = simulation + "algo/";
    std::string const fv = a + "fv_method/";
    auto const scheme    = r.maybe<int>(a + "time_integrator_type");
    if (!scheme and !r.find(a + "fv_method"))
        return std::nullopt;
    // an enum's value, checked before it narrows to the enum's uint8_t (257 is not Euler)
    auto const in_range = [](std::string const& path, int const v, auto const count) {
        if (v < 0 or v >= static_cast<int>(count))
            input::detail::fail(path + ": " + std::to_string(v) + " out of range");
        return v;
    };
    Mhd mhd;
    mhd.time_integrator = static_cast<Mhd::TimeIntegrator>(
        in_range(a + "time_integrator_type", scheme.value_or(0), Mhd::TimeIntegrator::count));
    mhd.gamma       = r.maybe<double>(fv + "heat_capacity_ratio").value_or(mhd.gamma);
    mhd.resistivity = r.maybe<double>(fv + "resistivity").value_or(mhd.resistivity);
    mhd.hyper_resistivity
        = r.maybe<double>(fv + "hyper_resistivity").value_or(mhd.hyper_resistivity);
    mhd.hyper_mode = static_cast<Ohm::HyperMode>(in_range(
        fv + "hyper_mode", r.maybe<int>(fv + "hyper_mode").value_or(0), Ohm::HyperMode::count));
    mhd.hall       = r.maybe<bool>(fv + "hall").value_or(mhd.hall);

    auto const same = [&](std::string const& path, auto const value) {
        if (auto const v = r.maybe<std::decay_t<decltype(value)>>(path); v and *v != value)
            input::detail::fail(path + ": not fv_method's");
    };
    for (auto const* op : {"to_primitive", "to_conservative"})
        same(a + op + "/heat_capacity_ratio", mhd.gamma);
    same(simulation + "mhd_state/to_conservative_init/heat_capacity_ratio", mhd.gamma);
    std::string const ct = a + "constrained_transport/";
    same(ct + "resistivity", mhd.resistivity);
    same(ct + "hyper_resistivity", mhd.hyper_resistivity);
    same(ct + "hyper_mode", static_cast<int>(mhd.hyper_mode));
    return mhd;
}

inline MhdState mhd_state(Reader& r)
{
    std::string const m = simulation + "mhd_state/";
    r.maybe<std::string>(m + "name");
    MhdState state;
    state.density  = r.profile(m + "density/initializer");
    state.pressure = r.profile(m + "pressure/initializer");
    for (std::size_t c = 0; c < 3; ++c)
    {
        std::string const xyz = std::string(1, "xyz"[c]) + "_component";
        state.velocity[c]     = r.profile(m + "velocity/initializer/" + xyz);
        state.magnetic[c]     = r.profile(m + "magnetic/initializer/" + xyz);
    }
    return state;
}

} // namespace plamn::input::dict

#endif /* PLAMN_INPUT_DICT_MHD_HPP */
