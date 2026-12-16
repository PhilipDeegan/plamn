#ifndef PLAMN_SIMULATOR_SIMULATOR_SUMS_HPP
#define PLAMN_SIMULATOR_SIMULATOR_SUMS_HPP

// plamn::Simulator: heavy debugging, -DDAMN_SUPER_DEBUG only: per stage sums that diff against
// the other code's in etc/compare/phare, forced regrids, rebalance checks:
// doc/simulator/simulator_sums.md
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

#include "plamn/core/data/particles/particle_iteration.hpp"

#include "plamn/simulator/simulator.hpp" // IWYU pragma: keep (the class)

#include "damn/comm/def.hpp"
#include "damn/comm/reduce.hpp"

#include "mkn/kul/range.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace plamn
{
template<auto opts>
void Simulator<opts>::debug_regrid_(int const ln, double const t)
{
    static std::vector<double> const times = [] {
        std::vector<double> out;
        if (auto const* env = std::getenv("PLAMN_DEBUG_REGRID_TIMES"))
        {
            std::string const s{env};
            for (std::size_t at = 0; at < s.size();)
            {
                auto const end = s.find(',', at);
                out.push_back(std::stod(s.substr(at, end - at)));
                at = end == std::string::npos ? s.size() : end + 1;
            }
        }
        return out;
    }();
    if (static_cast<std::size_t>(ln) + 1 != hierarchy_.levels.size() // the finest only
        or std::none_of(times.begin(), times.end(),
                        [&](double const x) { return std::abs(x - t) < 1e-12; }))
        return;
    std::vector<Box_t> boxes;
    for (auto const& p : hierarchy_.boxes.levels[ln].patches)
        boxes.push_back(p.box);
    std::printf("DEBUG_REGRID L%d t=%.10f %zu boxes\n", ln, t, boxes.size());
    std::fflush(stdout);
    regrid_level_(ln, boxes, t);
}

template<auto opts>
typename Simulator<opts>::RebalanceState Simulator<opts>::rebalance_state_()
{
    RebalanceState out;
    std::vector<std::string> names;
    for (auto const* v : {"EM_B_", "EM_E_"})
        for (auto const* c : {"x", "y", "z"})
            names.push_back(std::string{v} + c);
    if constexpr (Models_t::hybrid_on)
    {
        names.push_back("ions_charge_density");
        for (auto const* c : {"x", "y", "z"})
            names.push_back(std::string{"ions_charge_flux_"} + c);
        for (auto const& pop : models_.hybrid.population_names)
        {
            names.push_back(pop + "_density");
            for (auto const* c : {"x", "y", "z"})
                names.push_back(pop + "_flux_" + c);
        }
    }
    for (auto const ln : mkn::kul::range(hierarchy_.levels.size()))
    {
        if (models_.is_mhd(ln))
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
                    for (auto const d : mkn::kul::range(dimension))
                        sums[set * 4 + 3] += p.iCell()[d] + p.delta()[d];
                });
            };
            hybrid_level_(static_cast<int>(ln)).per_patch([&](auto& patch) {
                for (auto& pop : patch.ions)
                {
                    add(0, pop.domainParticles());
                    add(1, pop.levelGhostParticlesOld());
                }
            });
            if (hierarchy_.n_ranks > 1)
                damn::comm::all_reduce(std::span{sums}, damn::comm::Op::sum);
            out.particles.insert(out.particles.end(), sums.begin(), sums.end());
        }
    }
    return out;
}

template<auto opts>
void Simulator<opts>::check_rebalance_(RebalanceState const& before, double const t)
{
    auto const after = rebalance_state_();
    auto const close = [](double const a, double const b) {
        return std::abs(a - b) <= 1e-12 * std::max(1., std::abs(a));
    };
    std::string changed;
    if (after.values.size() != before.values.size())
        changed += " (the levels)";
    for (auto const k : mkn::kul::range(std::min(after.values.size(), before.values.size())))
    {
        auto const& a = before.values[k];
        auto const& b = after.values[k];
        bool same     = a.size() == b.size();
        for (auto const i : mkn::kul::range(same ? a.size() : 0))
            same = same and close(a[i], b[i]);
        if (!same)
            changed += " values#" + std::to_string(k);
    }
    for (auto const k : mkn::kul::range(std::min(after.particles.size(), before.particles.size())))
        if (!close(before.particles[k], after.particles[k]))
            changed += " particles#" + std::to_string(k);
    if (!changed.empty())
        throw std::runtime_error("plamn Simulator: the rebalance at t " + std::to_string(t)
                                 + " changed" + changed);
}

} // namespace plamn

#endif // PLAMN_SIMULATOR_SIMULATOR_SUMS_HPP
