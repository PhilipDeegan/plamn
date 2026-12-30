#ifndef PLAMN_LOAD_BALANCER_REBALANCE_HPP
#define PLAMN_LOAD_BALANCER_REBALANCE_HPP

// when level 0 (and so the finer levels) is rebalanced, and (-DDAMN_SUPER_DEBUG) that a rebalance
//  changed no value: it only moves data

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy
// IWYU pragma: no_forward_declare plamn::load_balancer::LoadBalancer

#include "plamn/core/data/particles/particle_iteration.hpp"
#include "plamn/core/data/particles/particles.hpp"

#include "plamn/solver/hybrid/level.hpp"
#include "plamn/solver/models.hpp"

#include "plamn/load_balancer/load_balancer.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/rebalance_check.hpp"
#include "damn/comm/def.hpp"
#include "damn/comm/gather.hpp"
#include "damn/comm/reduce.hpp"
#include "damn/core/logger.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/range.hpp"
#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>


namespace plamn::load_balancer
{

// a rebalance due at this step (steps: the run's). Automatic: every rank's level 0 workload
//  gathered when a check is due (collective, every rank agrees when)
template<auto opts>
MKN_KUL_FN_SIG_RET bool should_rebalance(LoadBalancer<opts.dimension>& lb,
                                         damn::amr::cartesian::Hierarchy<opts.dimension>& h,
                                         solver::Models<opts>& models, int steps, bool tagging);

// what a rebalance must keep (damn::amr::check_kept): per level, its quantities' domain values and
//  its particle sets' count, sums of w, v, x (collective). level_values(name, ln): every rank's
//  values of level ln, one per point, the same for any decomposition
template<auto opts>
MKN_KUL_FN_SIG_RET damn::amr::RebalanceKept
state(LoadBalancer<opts.dimension>& lb, damn::amr::cartesian::Hierarchy<opts.dimension>& h,
      solver::Models<opts>& models, auto&& level_values);

} // namespace plamn::load_balancer

namespace plamn::load_balancer::detail
{
// every local patch's level 0 domain particles
template<auto opts>
MKN_KUL_FN_SIG_RET double particle_count(solver::hybrid::HybridLevel<opts> level);
} // namespace plamn::load_balancer::detail

namespace plamn::load_balancer
{

template<auto opts>
bool should_rebalance(LoadBalancer<opts.dimension>& lb,
                      damn::amr::cartesian::Hierarchy<opts.dimension>& h,
                      solver::Models<opts>& models, int const steps, bool const tagging)
{
    if (!tagging)
        return false;
    return lb.schedule.due(steps, h.n_ranks, [&] {
        DAMN_LOG_SCOPE(1, "load_balancer::should_rebalance::automatic");
        solver::hybrid::HybridLevel<opts> level0{h, models, lb.log, 0};
        double mine = 0;
        if (lb.spec.mode == "homogeneous")
            for (auto const& p : level0.data().patches)
                mine += static_cast<double>(p.box.size());
        else
            mine = detail::particle_count(level0);
        return damn::comm::all_gather(mine);
    });
}

template<auto opts>
damn::amr::RebalanceKept state(LoadBalancer<opts.dimension>& lb,
                               damn::amr::cartesian::Hierarchy<opts.dimension>& h,
                               solver::Models<opts>& models, auto&& level_values)
{
    using Models_t = solver::Models<opts>;
    damn::amr::RebalanceKept out;
    std::vector<std::string> names;
    for (auto const* v : {"EM_B_", "EM_E_"})
        for (auto const* c : {"x", "y", "z"})
            names.push_back(std::string{v} + c);
    if constexpr (Models_t::hybrid_on)
    {
        names.push_back("ions_charge_density");
        for (auto const* c : {"x", "y", "z"})
            names.push_back(std::string{"ions_charge_flux_"} + c);
        for (auto const& pop : models.hybrid.population_names)
        {
            names.push_back(pop + "_density");
            for (auto const* c : {"x", "y", "z"})
                names.push_back(pop + "_flux_" + c);
        }
    }
    for (auto const ln : mkn::kul::range(h.levels.size()))
    {
        if (models.is_mhd(ln))
            continue;
        for (auto const& name : names)
            out.values.push_back(level_values(name, ln));
        if constexpr (Models_t::hybrid_on)
        {
            std::array<double, 8> sums{}; // domain, old level ghosts: count, w, v, x
            auto const add = [&](std::size_t const set, auto const& particles) {
                core::for_each_particle(particles, [&](auto const& p) {
                    sums[set * 4] += 1;
                    sums[set * 4 + 1] += p.weight();
                    for (auto const v : p.v())
                        sums[set * 4 + 2] += v;
                    for (auto const d : mkn::kul::range(opts.dimension))
                        sums[set * 4 + 3] += p.iCell()[d] + p.delta()[d];
                });
            };
            solver::hybrid::HybridLevel<opts>{h, models, lb.log, ln}.per_patch([&](auto& patch) {
                for (auto& pop : patch.ions)
                {
                    add(0, pop.domainParticles());
                    add(1, pop.levelGhostParticlesOld());
                }
            });
            if (h.n_ranks > 1)
                damn::comm::all_reduce(std::span{sums}, damn::comm::Op::sum);
            out.sums.insert(out.sums.end(), sums.begin(), sums.end());
        }
    }
    return out;
}

} // namespace plamn::load_balancer

namespace plamn::load_balancer::detail
{

template<auto opts>
double particle_count(solver::hybrid::HybridLevel<opts> level)
{
    std::size_t n = 0;
    level.per_patch([&](auto& patch) {
        for (auto& pop : patch.ions)
            n += core::particle_count(pop.domainParticles());
    });
    return static_cast<double>(n);
}

} // namespace plamn::load_balancer::detail

#endif // PLAMN_LOAD_BALANCER_REBALANCE_HPP
