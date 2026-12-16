#ifndef PLAMN_LOAD_BALANCER_SETUP_HPP
#define PLAMN_LOAD_BALANCER_SETUP_HPP

// the load balancer from the input (and its PLAMN_ overrides)

#include "plamn/initializer/data_provider.hpp"

#include "plamn/amr/load_balancing.hpp"

#include "plamn/load_balancer/load_balancer.hpp"

#include "dict.hpp"
#include "mkn/kul/env.hpp"

#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace plamn::load_balancer
{
// simulation/AMR/loadbalancing's partition, spill, near_band (PLAMN_PARTITION, PLAMN_SPILL,
//  PLAMN_NEAR_BAND)
void setup_partition(Spec& spec, initializer::Dict const& dict);
// simulation/AMR/loadbalancing's rebalances (with tagging only: a level 0 rebalance regrids
//  the finer levels on their clustered boxes)
template<std::size_t dim>
void setup(LoadBalancer<dim>& lb, initializer::Dict const& dict, bool tagging);
// the decomposition log (simulation/AMR/decomposition, PLAMN_DECOMPOSITION,
//  PLAMN_DECOMPOSITION_EVERY), its file truncated on rank 0: last of the setup, so a run rejected
//  before keeps the previous run's log
template<std::size_t dim>
void setup_log(LoadBalancer<dim>& lb, initializer::Dict const& dict, int rank);



inline void setup_partition(Spec& spec, initializer::Dict const& dict)
{
    spec.partition
        = cppdict::get_value(dict, "simulation/AMR/loadbalancing/partition", std::string{"levels"});
    if (auto const* env = std::getenv("PLAMN_PARTITION"); env and *env)
        spec.partition = env;
    if (spec.partition != "levels" and spec.partition != "keep" and spec.partition != "finest"
        and spec.partition != "aligned")
        throw std::runtime_error("plamn Simulator: partition levels, keep, finest or aligned, not "
                                 + spec.partition);
    spec.spill = cppdict::get_value(dict, "simulation/AMR/loadbalancing/spill", -1.);
    if (auto const* env = std::getenv("PLAMN_SPILL"); env and *env)
        spec.spill = std::stod(env);
    spec.near_band = mkn::kul::env::get_as<int>(
        "PLAMN_NEAR_BAND", cppdict::get_value(dict, "simulation/AMR/loadbalancing/near_band", -1));
}

template<std::size_t dim>
void setup(LoadBalancer<dim>& lb, initializer::Dict const& dict, bool const tagging)
{
    auto const& amr = dict["simulation"]["AMR"];
    if (tagging and amr.contains("loadbalancing"))
    {
        auto const& in = amr["loadbalancing"];
        auto const get = [&](std::string const& key, auto const fallback) {
            return in.contains(key) ? in[key].template to<std::decay_t<decltype(fallback)>>()
                                    : fallback;
        };
        auto& spec              = lb.spec;
        spec.active             = get("active", false);
        spec.automatic          = get("auto", false);
        spec.on_init            = get("on_init", false);
        spec.every              = get("every", std::size_t{0});
        spec.mode               = get("mode", std::string{"nppc"});
        spec.tolerance          = get("tolerance", 0.05);
        spec.next_rebalance     = get("next_rebalance", std::size_t{200});
        spec.backoff            = get("next_rebalance_backoff_multiplier", std::size_t{2});
        spec.max_next_rebalance = get("max_next_rebalance", std::size_t{1000});
        amr::CoarsestRebalanceCheck check{spec.next_rebalance, spec.backoff,
                                          spec.max_next_rebalance, spec.tolerance};
        check.steps_to_next_check = spec.on_init ? 0 : check.interval;
        lb.check.emplace(check);
    }
}

template<std::size_t dim>
void setup_log(LoadBalancer<dim>& lb, initializer::Dict const& dict, int const rank)
{
    auto& log = lb.log;
    log.path  = cppdict::get_value(dict, "simulation/AMR/decomposition/log", std::string{});
    if (auto const* env = std::getenv("PLAMN_DECOMPOSITION"); env and *env)
        log.path = env;
    log.every = cppdict::get_value(dict, "simulation/AMR/decomposition/every", 0);
    if (auto const* env = std::getenv("PLAMN_DECOMPOSITION_EVERY"); env and *env)
        log.every = std::stoi(env);
    if (!log.path.empty() and rank == 0)
        std::ofstream{log.path, std::ios::trunc};
}

} // namespace plamn::load_balancer

#endif // PLAMN_LOAD_BALANCER_SETUP_HPP
