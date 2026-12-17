#ifndef PLAMN_SIMULATOR_WORK_MODE_HPP
#define PLAMN_SIMULATOR_WORK_MODE_HPP

// the simulation's work mode from its dict: doc/simulator/work_mode.md

#include "plamn/solver/work_mode.hpp"

#include <string>

namespace plamn
{

// sim: the dict's "simulation". Its "work_mode" (mode), every mode read and the mode active;
//  none: whole_patch
template<typename Dict>
solver::WorkModeSpec work_mode_from(Dict const& sim)
{
    using enum solver::WorkMode;
    solver::WorkModeSpec spec = solver::WorkModeSpec::of<whole_patch>();
    if (!sim.contains("work_mode"))
        return spec;

    spec.set<distance_first_overlaps>();
    std::string const mode = sim["work_mode"]["mode"];
    spec.select(mode);
    spec([](auto const& dao) { dao.validate(); });
    return spec;
}

} // namespace plamn

#endif /*PLAMN_SIMULATOR_WORK_MODE_HPP*/
