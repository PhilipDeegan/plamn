#ifndef PLAMN_SIMULATOR_SIMULATOR_SUMS_HPP
#define PLAMN_SIMULATOR_SIMULATOR_SUMS_HPP

// plamn::Simulator: heavy debugging, -DDAMN_SUPER_DEBUG only: per stage sums that diff against
// the other code's in etc/compare/phare, forced regrids, rebalance checks:
// doc/simulator/simulator_sums.md
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

#include "plamn/simulator/simulator.hpp" // IWYU pragma: keep (the class)

#include <algorithm>
#include <cstdio>
#include <cstdlib>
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


} // namespace plamn

#endif // PLAMN_SIMULATOR_SIMULATOR_SUMS_HPP
