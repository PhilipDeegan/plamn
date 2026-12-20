#ifndef PLAMN_SIMULATOR_WORK_MODE_HPP
#define PLAMN_SIMULATOR_WORK_MODE_HPP

// the simulation's work mode from its dict: doc/simulator/work_mode.md

#include "plamn/solver/work_mode.hpp"

#include "dict.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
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

// sim: the dict's "simulation". Its "work_mode/clusters": a hybrid level's step a cluster at a time
//  (solver::hybrid::each_cluster), none: the level at once
template<typename Dict>
bool work_mode_clusters_from(Dict const& sim)
{
    return cppdict::get_value(sim, "work_mode/clusters", 0) != 0;
}

// work_mode/groups: worker threads for the finer levels' patch work and for level 0's (each
//  taking the other's tasks when it has none, if steal), the main thread driving them; quantum:
//  patches a task of level 0's stages held back (clusters coupling lag). finer 0: none (the
//  thread pools)
struct WorkGroups
{
    std::size_t finer = 0, coarse = 0;
    bool steal          = true;
    std::size_t quantum = 0; // 0: by particles, a few tasks a worker
    // level 0's held back stages' copies run after each finer step (Simulator::StepOps::advance),
    //  0: spread evenly over the finer steps
    std::size_t segments = 0;
    // tasks a worker of the finer levels' patch work and of level 0's, 0: a task a patch
    std::size_t finer_chunks = 0, coarse_chunks = 0;
};

template<typename Dict>
WorkGroups work_groups_from(Dict const& sim)
{
    auto const get = [&](char const* key, int const otherwise) {
        return cppdict::get_value(sim, std::string{"work_mode/groups/"} + key, otherwise);
    };
    auto const finer = get("finer", 0), coarse = get("coarse", 0), quantum = get("quantum", 0);
    if (finer < 0 or coarse < 0 or quantum < 0)
        throw std::runtime_error("plamn work_mode groups: finer, coarse, quantum >= 0");
    return {.finer         = static_cast<std::size_t>(finer),
            .coarse        = static_cast<std::size_t>(coarse),
            .steal         = get("steal", 1) != 0,
            .quantum       = static_cast<std::size_t>(quantum),
            .segments      = static_cast<std::size_t>(std::max(get("segments", 0), 0)),
            .finer_chunks  = static_cast<std::size_t>(std::max(get("chunks/finer", 0), 0)),
            .coarse_chunks = static_cast<std::size_t>(std::max(get("chunks/coarse", 0), 0))};
}

// sim: the dict's "simulation". Its "work_mode/timeline": where the timeline goes, none: off
template<typename Dict>
std::string work_timeline_from(Dict const& sim)
{
    return cppdict::get_value(sim, "work_mode/timeline", std::string{});
}

} // namespace plamn

#endif /*PLAMN_SIMULATOR_WORK_MODE_HPP*/
