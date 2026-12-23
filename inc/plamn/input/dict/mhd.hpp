#ifndef PLAMN_INPUT_DICT_MHD_HPP
#define PLAMN_INPUT_DICT_MHD_HPP

#include "plamn/input/def.hpp"
#include "plamn/input/dict/reader.hpp"
#include "plamn/input/mhd.hpp"
#include "plamn/input/ohm.hpp"

#include <optional>
#include <string>
#include <type_traits>

// the MHD model's input from simulation/algo (input/dict/reader.hpp)
namespace plamn::input::dict
{

// none without algo/fv_method nor algo/time_integrator_type (no MHD level); time_integrator_type
//  and hyper_mode: their enums' values (pyphare's add_enum_int). pyphare writes gamma, the
//  resistivities and hyper_mode again for the other MHD operators: the same, or refused
inline std::optional<Mhd> mhd(Reader& r)
{
    std::string const a  = simulation + "algo/";
    std::string const fv = a + "fv_method/";
    auto const scheme    = r.maybe<int>(a + "time_integrator_type");
    if (!scheme and !r.find(a + "fv_method"))
        return std::nullopt;
    Mhd mhd;
    mhd.time_integrator = static_cast<Mhd::TimeIntegrator>(scheme.value_or(0)); // 0: MHDOff
    mhd.gamma           = r.maybe<double>(fv + "heat_capacity_ratio").value_or(mhd.gamma);
    mhd.resistivity     = r.maybe<double>(fv + "resistivity").value_or(mhd.resistivity);
    mhd.hyper_resistivity
        = r.maybe<double>(fv + "hyper_resistivity").value_or(mhd.hyper_resistivity);
    mhd.hyper_mode = static_cast<Ohm::HyperMode>(r.maybe<int>(fv + "hyper_mode").value_or(0));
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

} // namespace plamn::input::dict

#endif /* PLAMN_INPUT_DICT_MHD_HPP */
