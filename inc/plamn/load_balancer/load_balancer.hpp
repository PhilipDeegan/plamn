#ifndef PLAMN_LOAD_BALANCER_LOAD_BALANCER_HPP
#define PLAMN_LOAD_BALANCER_LOAD_BALANCER_HPP

// what the load balancer keeps: its input, when it looks at the workloads next, its decomposition
//  log. Its operations are free functions beside it: doc/load_balancer/load_balancer.md

#include "plamn/input/simulation.hpp"
#include "plamn/load_balancer/decomposition_log.hpp"

#include "damn/amr/rebalance_check.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cstddef>
#include <optional>
#include <stdexcept>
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

    // input, checked: level 0's rebalances if it is hybrid (an MHD level 0's: not yet), as
    //  registered, else the defaults (on); the patches' ranks from decomposition
    MKN_KUL_FN_SIG_RET static Spec from(std::optional<input::LoadBalancing> const& input,
                                        input::Decomposition const& decomposition,
                                        bool level0_hybrid);
};

template<std::size_t dim>
struct LoadBalancer
{
    // cells per direction of the blocks level 0 is cut on when rebalanced
    static constexpr int block = 8;

    Spec spec{};
    std::optional<damn::amr::CoarsestRebalanceCheck>
        check{}; // automatic: when to gather the workloads
    DecompositionLog<dim> log{};

    // the simulation's load balancing and decomposition log; the log's file untouched (open_log)
    MKN_KUL_FN_SIG_RET static LoadBalancer from(input::Simulation const& sim, bool level0_hybrid);
};



inline Spec Spec::from(std::optional<input::LoadBalancing> const& input,
                       input::Decomposition const& decomposition, bool const level0_hybrid)
{
    auto const& d = decomposition;
    if (d.partition != "levels" and d.partition != "keep" and d.partition != "finest"
        and d.partition != "aligned")
        throw std::runtime_error("plamn: partition levels, keep, finest or aligned, not "
                                 + d.partition);
    auto const in = input.value_or(input::LoadBalancing{});
    if (in.mode != "nppc" and in.mode != "homogeneous")
        throw std::runtime_error("plamn: load balancing mode nppc or homogeneous, not " + in.mode);
    if (!(in.tolerance >= 0 and in.tolerance <= 1)) // an imbalance past 100%: never
        throw std::runtime_error("plamn: load balancing tolerance in [0, 1]");
    return Spec{.active             = level0_hybrid and in.rebalances(),
                .automatic          = in.automatic,
                .on_init            = in.on_init,
                .every              = in.every,
                .mode               = in.mode,
                .tolerance          = in.tolerance,
                .next_rebalance     = in.next_rebalance,
                .backoff            = in.next_rebalance_backoff,
                .max_next_rebalance = in.max_next_rebalance,
                .partition          = d.partition,
                .spill              = d.spill,
                .near_band          = d.near_band};
}

template<std::size_t dim>
LoadBalancer<dim> LoadBalancer<dim>::from(input::Simulation const& sim, bool const level0_hybrid)
{
    LoadBalancer lb{.spec = Spec::from(sim.load_balancing, sim.decomposition, level0_hybrid),
                    .log  = DecompositionLog<dim>::from(sim.decomposition)};
    if (auto const& spec = lb.spec; spec.active)
    {
        damn::amr::CoarsestRebalanceCheck check{spec.next_rebalance, spec.backoff,
                                                spec.max_next_rebalance, spec.tolerance};
        check.steps_to_next_check = spec.on_init ? 0 : check.interval;
        lb.check.emplace(check);
    }
    return lb;
}

} // namespace plamn::load_balancer

#endif // PLAMN_LOAD_BALANCER_LOAD_BALANCER_HPP
