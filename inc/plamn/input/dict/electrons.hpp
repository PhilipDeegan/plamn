#ifndef PLAMN_INPUT_DICT_ELECTRONS_HPP
#define PLAMN_INPUT_DICT_ELECTRONS_HPP

#include "plamn/input/dict/reader.hpp"
#include "plamn/input/electrons.hpp"

#include <optional>
#include <stdexcept>
#include <string>

// the electrons from simulation/electrons/pressure_closure (input/dict/reader.hpp)
namespace plamn::input::dict
{

// isothermal when the dict has none (an MHD only simulation)
inline Electrons electrons(Reader& r)
{
    std::string const p = simulation + "electrons/pressure_closure/";
    auto const closure  = r.maybe<std::string>(p + "name").value_or("isothermal");
    if (closure != "isothermal")
        throw std::runtime_error("plamn::input: electrons " + closure
                                 + ": isothermal only in the schema yet");
    return Electrons::of<Closure::isothermal>({.Te = r.maybe<double>(p + "Te").value_or(0.)});
}

} // namespace plamn::input::dict

#endif /* PLAMN_INPUT_DICT_ELECTRONS_HPP */
