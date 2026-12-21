#ifndef PLAMN_INPUT_DICT_OHM_HPP
#define PLAMN_INPUT_DICT_OHM_HPP

#include "plamn/input/dict/reader.hpp"
#include "plamn/input/ohm.hpp"

#include <optional>
#include <string>

// Ohm's law's dissipation from simulation/algo/ohm (input/dict/reader.hpp)
namespace plamn::input::dict
{

// hyper_mode: Ohm::HyperMode's value, constant when missing
inline Ohm ohm(Reader& r)
{
    std::string const o = simulation + "algo/ohm/";
    Ohm ohm;
    ohm.resistivity = r.maybe<double>(o + "resistivity").value_or(ohm.resistivity);
    ohm.hyper_resistivity
        = r.maybe<double>(o + "hyper_resistivity").value_or(ohm.hyper_resistivity);
    ohm.hyper_mode = static_cast<Ohm::HyperMode>(r.maybe<int>(o + "hyper_mode").value_or(0));
    return ohm;
}

} // namespace plamn::input::dict

#endif /* PLAMN_INPUT_DICT_OHM_HPP */
