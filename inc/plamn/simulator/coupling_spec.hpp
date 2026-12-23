#ifndef PLAMN_SIMULATOR_COUPLING_SPEC_HPP
#define PLAMN_SIMULATOR_COUPLING_SPEC_HPP

// what a model boundary feeds back (the hybrid level over an MHD level into it), as pieces picked
//  per context: doc/simulator/coupling.md, #238. The input's (input/coupling.hpp)

#include "plamn/input/coupling.hpp" // IWYU pragma: export (the simulator's names are its)

#include "damn/core/def.hpp"

namespace plamn::simulator::coupling
{
using input::coupling::Area;
using input::coupling::Energy;
using input::coupling::Feedback;
using input::coupling::MassFlux;
using input::coupling::Momentum;
using input::coupling::Pressure;
using input::coupling::Reflux;
using input::coupling::Timing;
using Spec = input::Coupling;

// the input's, checked
MKN_KUL_FN_SIG_RET inline Spec spec_from(input::Coupling const& coupling)
{
    input::check(coupling);
    return coupling;
}

MKN_KUL_FN_SIG_RET constexpr bool syncs(Spec const& spec)
{
    return input::syncs(spec);
}
MKN_KUL_FN_SIG_RET constexpr bool refluxes(Spec const& spec)
{
    return input::refluxes(spec);
}

} // namespace plamn::simulator::coupling

#endif // PLAMN_SIMULATOR_COUPLING_SPEC_HPP
