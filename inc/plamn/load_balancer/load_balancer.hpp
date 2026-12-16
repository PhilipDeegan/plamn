#ifndef PLAMN_LOAD_BALANCER_LOAD_BALANCER_HPP
#define PLAMN_LOAD_BALANCER_LOAD_BALANCER_HPP

// what the load balancer keeps: its input, when it looks at the workloads next, its decomposition
//  log. Its operations are free functions beside it: doc/load_balancer/load_balancer.md

#include "plamn/initializer/data_provider.hpp"

#include "plamn/amr/load_balancing.hpp"

#include "plamn/load_balancer/decomposition_log.hpp"

#include "dict.hpp"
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

    // sim: the input's "simulation"; the rebalances with tagging only (a level 0 rebalance
    //  regrids the finer levels on their clustered boxes)
    MKN_KUL_FN_SIG_RET static Spec from(initializer::Dict const& sim, bool tagging);
};

template<std::size_t dim>
struct LoadBalancer
{
    // cells per direction of the blocks level 0 is cut on when rebalanced
    static constexpr int block = 8;

    Spec spec{};
    std::optional<amr::CoarsestRebalanceCheck> check{}; // automatic: when to gather the workloads
    DecompositionLog<dim> log{};

    // sim: the input's "simulation"; the log's file untouched (open_log)
    MKN_KUL_FN_SIG_RET static LoadBalancer from(initializer::Dict const& sim, bool tagging);
};



inline Spec Spec::from(initializer::Dict const& sim, bool const tagging)
{
    Spec spec{};
    auto const& amr = sim["AMR"];
    if (!amr.contains("loadbalancing"))
        return spec;
    auto const& in = amr["loadbalancing"];
    spec.partition = cppdict::get_value(in, "partition", spec.partition);
    if (spec.partition != "levels" and spec.partition != "keep" and spec.partition != "finest"
        and spec.partition != "aligned")
        throw std::runtime_error("plamn: partition levels, keep, finest or aligned, not "
                                 + spec.partition);
    spec.spill     = cppdict::get_value(in, "spill", spec.spill);
    spec.near_band = cppdict::get_value(in, "near_band", spec.near_band);
    if (!tagging)
        return spec;
    spec.active         = cppdict::get_value(in, "active", spec.active);
    spec.automatic      = cppdict::get_value(in, "auto", spec.automatic);
    spec.on_init        = cppdict::get_value(in, "on_init", spec.on_init);
    spec.every          = cppdict::get_value(in, "every", spec.every);
    spec.mode           = cppdict::get_value(in, "mode", spec.mode);
    spec.tolerance      = cppdict::get_value(in, "tolerance", spec.tolerance);
    spec.next_rebalance = cppdict::get_value(in, "next_rebalance", spec.next_rebalance);
    spec.backoff        = cppdict::get_value(in, "next_rebalance_backoff_multiplier", spec.backoff);
    spec.max_next_rebalance = cppdict::get_value(in, "max_next_rebalance", spec.max_next_rebalance);
    return spec;
}

template<std::size_t dim>
LoadBalancer<dim> LoadBalancer<dim>::from(initializer::Dict const& sim, bool const tagging)
{
    LoadBalancer lb{.spec = Spec::from(sim, tagging), .log = DecompositionLog<dim>::from(sim)};
    if (tagging and sim["AMR"].contains("loadbalancing"))
    {
        auto const& spec = lb.spec;
        amr::CoarsestRebalanceCheck check{spec.next_rebalance, spec.backoff,
                                          spec.max_next_rebalance, spec.tolerance};
        check.steps_to_next_check = spec.on_init ? 0 : check.interval;
        lb.check.emplace(check);
    }
    return lb;
}

} // namespace plamn::load_balancer

#endif // PLAMN_LOAD_BALANCER_LOAD_BALANCER_HPP
