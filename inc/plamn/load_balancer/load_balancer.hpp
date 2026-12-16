#ifndef PLAMN_LOAD_BALANCER_LOAD_BALANCER_HPP
#define PLAMN_LOAD_BALANCER_LOAD_BALANCER_HPP

// what the load balancer keeps: its input, when it looks at the workloads next, its decomposition
//  log. Its operations are free functions beside it: doc/load_balancer/load_balancer.md

#include "plamn/amr/load_balancing.hpp"

#include "plamn/load_balancer/decomposition_log.hpp"

#include <cstddef>
#include <optional>
#include <string>

namespace plamn::load_balancer
{
// simulation/AMR/loadbalancing (pyphare's LoadBalancer): the rebalances, with
//  refinement="tagging"; how a level's patches get their ranks, plamn's (etc/compare/phare keeps
//  "levels"): doc/simulator/simulator.md
struct Spec
{
    bool active = false, automatic = false, on_init = false;
    std::size_t every          = 0;
    std::string mode           = "nppc";
    double tolerance           = 0.05;
    std::size_t next_rebalance = 200, backoff = 2, max_next_rebalance = 1000;
    std::string partition = "levels";
    double spill          = -1;
    int near_band         = -1; // -1: the default
};

template<std::size_t dim>
struct LoadBalancer
{
    // cells per direction of the blocks level 0 is cut on when rebalanced
    static constexpr int block = 8;

    Spec spec;
    std::optional<amr::CoarsestRebalanceCheck> check; // automatic: when to gather the workloads
    DecompositionLog<dim> log;
};

} // namespace plamn::load_balancer

#endif // PLAMN_LOAD_BALANCER_LOAD_BALANCER_HPP
