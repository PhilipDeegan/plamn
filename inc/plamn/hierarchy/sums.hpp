#ifndef PLAMN_HIERARCHY_SUMS_HPP
#define PLAMN_HIERARCHY_SUMS_HPP

// heavy debugging, -DDAMN_SUPER_DEBUG only: a level's per resource sums at a stage of the step,
//  printed to diff against the other code's in etc/compare/phare: doc/simulator/simulator_sums.md

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy

#include "plamn/core/models/quantities/quantity.hpp"

#include "damn/amr/box_data.hpp"
#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/centering.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::hierarchy
{
// models' level ln: each resource's domain and ghost sums (fields), its count (particles)
template<std::size_t dim>
void sums(damn::amr::cartesian::Hierarchy<dim> const& h, auto& models, std::size_t ln,
          char const* stage, double t);
} // namespace plamn::hierarchy

namespace plamn::hierarchy::detail
{
// plamn's resource names as the compared code's debug sums label them
inline std::string sums_label(std::string const& name);
} // namespace plamn::hierarchy::detail

namespace plamn::hierarchy
{

template<std::size_t dim>
void sums(damn::amr::cartesian::Hierarchy<dim> const& h, auto& models, std::size_t const ln,
          char const* const stage, double const t)
{
    using Pt = std::array<int, dim>;
    models.visit(ln, [&](auto& model) {
        auto& ld     = model.levels[static_cast<int>(ln)];
        auto const n = damn::amr::size(ld);
        if (n == 0)
            return;
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::sort(order.begin(), order.end(), [&](auto a, auto b) {
            return ld.patches[a].box.lower.toArray() < ld.patches[b].box.lower.toArray();
        });
        Pt llo, lhi;
        llo.fill(std::numeric_limits<int>::max());
        lhi.fill(std::numeric_limits<int>::min());
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t d = 0; d < dim; ++d)
            {
                llo[d] = std::min(llo[d], ld.patches[i].box.lower[d]);
                lhi[d] = std::max(lhi[d], ld.patches[i].box.upper[d]);
            }
        std::vector<std::string> names; // the model's resources, as its patches list them
        for_each_resource(*ld.data[order[0]],
                          [&](std::string_view const name, auto&&) { names.emplace_back(name); });
        std::string const where
            = h.n_ranks > 1 ? "R" + std::to_string(h.rank) + " " : std::string{};

        for (auto const& name : names)
        {
            double domain = 0, ghost = 0;
            std::size_t count = 0;
            bool particles    = false;
            std::set<Pt> seen;
            for (auto const i : order)
            {
                auto const& cells = ld.patches[i].box;
                damn::amr::with_resource(ld.data[i], name, [&](auto& r) {
                    using R = std::decay_t<decltype(r)>;
                    if constexpr (damn::amr::BoxData<R, dim>)
                    {
                        auto const cent = damn::core::centering<dim>(*r.field);
                        damn::core::for_each_point(ghost_box(r, cells), [&](auto const& p) {
                            bool level_node = true, owned = true;
                            Pt k;
                            for (std::size_t d = 0; d < dim; ++d)
                            {
                                k[d]            = p[d];
                                bool const prim = cent[d] == core::Centering::primal;
                                level_node
                                    = level_node and p[d] >= llo[d] and p[d] <= lhi[d] + prim;
                                owned = owned
                                        and ((p[d] >= cells.lower[d] and p[d] <= cells.upper[d])
                                             or (prim and p[d] == lhi[d] + 1
                                                 and cells.upper[d] == lhi[d]));
                            }
                            if (level_node and owned)
                                domain += value(r, cells, p);
                            else if (!level_node and seen.insert(k).second)
                                ghost += value(r, cells, p);
                        });
                    }
                    else if constexpr (requires { r.particles->size(); })
                    {
                        particles = true;
                        count += r.particles->size();
                    }
                });
            }
            auto const label = detail::sums_label(name);
            if (particles)
                std::printf("%sSUMS L%zu t=%.10f %-14s %-24s n %zu\n", where.c_str(), ln, t, stage,
                            label.c_str(), count);
            else
                std::printf("%sSUMS L%zu t=%.10f %-14s %-24s dom % .17e gh % .17e\n", where.c_str(),
                            ln, t, stage, label.c_str(), domain, ghost);
        }
        std::fflush(stdout);
    });
}

} // namespace plamn::hierarchy

namespace plamn::hierarchy::detail
{

inline std::string sums_label(std::string const& name)
{
    static std::map<std::string, std::string> const phare{{"EM_B_x", "Bx"},
                                                          {"EM_B_y", "By"},
                                                          {"EM_B_z", "Bz"},
                                                          {"EM_E_x", "Ex"},
                                                          {"EM_E_y", "Ey"},
                                                          {"EM_E_z", "Ez"},
                                                          {"EMPred_B_x", "PredBx"},
                                                          {"EMPred_B_y", "PredBy"},
                                                          {"EMPred_B_z", "PredBz"},
                                                          {"EMPred_E_x", "PredEx"},
                                                          {"EMPred_E_y", "PredEy"},
                                                          {"EMPred_E_z", "PredEz"},
                                                          {"EMAvg_B_x", "AvgBx"},
                                                          {"EMAvg_B_y", "AvgBy"},
                                                          {"EMAvg_B_z", "AvgBz"},
                                                          {"EMAvg_E_x", "AvgEx"},
                                                          {"EMAvg_E_y", "AvgEy"},
                                                          {"EMAvg_E_z", "AvgEz"},
                                                          {"ions_charge_density", "rhoC"}};
    auto const it = phare.find(name);
    return it == phare.end() ? name : it->second;
}

} // namespace plamn::hierarchy::detail

#endif // PLAMN_HIERARCHY_SUMS_HPP
