#ifndef PLAMN_SIMULATOR_CLUSTERS_HPP
#define PLAMN_SIMULATOR_CLUSTERS_HPP

// the simulation's clusters from its dict: doc/simulator/clusters.md

#include "plamn/core/data/clusters.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace plamn
{

// sim: the dict's "simulation". Its "clusters" (mode, then a tree per mode that has params),
//  every mode given read and the mode active; none: a patch each
template<typename Dict>
core::ClustersSpec clusters_from(Dict const& sim)
{
    using enum core::ClustersMode;
    core::ClustersSpec spec = core::ClustersSpec::of<patch>();
    if (!sim.contains("clusters"))
        return spec;

    auto const& clusters = sim["clusters"];
    spec.set<all>();
    spec.set<coupling>();
    if (clusters.contains("coupling"))
    {
        auto const& c    = clusters["coupling"];
        int const margin = c.contains("margin") ? int{c["margin"]} : -1;
        if (margin < -1)
            throw std::runtime_error("plamn clusters: coupling/margin -1 (a phase's) or above");
        int const lag = c.contains("lag") ? int{c["lag"]} : 0;
        if (lag < 0 or lag > 9)
            throw std::runtime_error("plamn clusters: coupling/lag 0 to 9 stages");
        int const retune = c.contains("retune") ? int{c["retune"]} : 0;
        if (retune < 0 or retune == 1)
            throw std::runtime_error("plamn clusters: coupling/retune 0 (off) or 2 and above");
        spec.set<coupling>({.margin = margin,
                            .lag    = static_cast<std::size_t>(lag),
                            .retune = static_cast<std::size_t>(retune)});
    }
    if (clusters.contains("blocks"))
    {
        int const side = clusters["blocks"]["side"];
        if (side < 1)
            throw std::runtime_error("plamn clusters: blocks/side above 0");
        spec.set<blocks>({.side = static_cast<std::size_t>(side)});
    }
    std::string const mode = clusters["mode"];
    spec.select(mode);
    spec([](auto const& dao) { dao.validate(); }); // throws if the mode's tree is missing
    return spec;
}

} // namespace plamn

#endif /*PLAMN_SIMULATOR_CLUSTERS_HPP*/
