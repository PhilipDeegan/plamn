#ifndef PLAMN_LOAD_BALANCER_RECORD_HPP
#define PLAMN_LOAD_BALANCER_RECORD_HPP

// a line of the decomposition log: doc/load_balancer/decomposition_log.md
// collective: the weights are summed over the ranks, so every rank calls it at the same points

// IWYU pragma: no_forward_declare damn::amr::Patch
// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy
// IWYU pragma: no_forward_declare plamn::load_balancer::LoadBalancer
// IWYU pragma: no_include "damn/amr/inter_level.hpp"
// IWYU pragma: no_include "damn/amr/keep_partition.hpp"
// IWYU pragma: no_include <format>

#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/mhd/model.hpp"
#include "plamn/solver/models.hpp"

#include "plamn/load_balancer/decomposition_log.hpp"
#include "plamn/load_balancer/load_balancer.hpp"
#include "plamn/load_balancer/weights.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/hierarchy.hpp" // IWYU pragma: keep (Patch: the others forward declare it)
#include "damn/amr/metrics.hpp"
#include "damn/amr/regrid.hpp"
#include "damn/amr/topology.hpp"
#include "damn/comm/def.hpp"
#include "damn/comm/reduce.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/logger.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "phlop/timing/scope.hpp"

#include <cstddef>
#include <fstream>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>


namespace plamn::load_balancer
{

// what a line is about: the event (init, regrid, rebalance, sample) at time t, the run's step
struct Record
{
    std::string event;
    double t    = 0;
    int step    = 0;
    bool always = false; // else only if the decomposition changed since the last line
    std::vector<double> const& cell_width;
};

// the log's file truncated on rank 0 if it is on: last of the setup, so a run rejected before
//  keeps the previous run's log
template<std::size_t dim>
void open_log(DecompositionLog<dim> const& log, int rank);
// a line if the log is on (and, unless always, the decomposition changed): every level's patches,
//  weights, metrics, busy time since the last line, the migration from the last line's
template<auto opts>
void record(LoadBalancer<opts.dimension>& lb, damn::amr::cartesian::Hierarchy<opts.dimension>& h,
            solver::Models<opts>& models, Record const& at);

} // namespace plamn::load_balancer

namespace plamn::load_balancer::detail
{
// the cells about a patch its work reads: the field ghost width
template<auto opts>
MKN_KUL_FN_SIG_RET constexpr int reach();
// the particle push timed per patch (a per patch mover)
template<auto opts>
MKN_KUL_FN_SIG_RET constexpr bool busy_push();
// a JSON array of a range of numbers
void json_array(std::ostream& os, auto const& values);
// {"Self": n, ...} of a per Distance count
void json_distances(std::ostream& os, auto const& counts);
} // namespace plamn::load_balancer::detail

namespace plamn::load_balancer
{

template<std::size_t dim>
void open_log(DecompositionLog<dim> const& log, int const rank)
{
    if (!log.path.empty() and rank == 0)
        std::ofstream{log.path, std::ios::trunc};
}

template<auto opts>
void record(LoadBalancer<opts.dimension>& lb, damn::amr::cartesian::Hierarchy<opts.dimension>& h,
            solver::Models<opts>& models, Record const& at)
{
    auto& d = lb.log;
    if (d.path.empty())
        return;
    auto const same = [&] {
        if (!d.last or d.last->levels.size() != h.boxes.levels.size())
            return false;
        for (std::size_t ln = 0; ln < h.boxes.levels.size(); ++ln)
            if (!damn::amr::same_decomposition(d.last->levels[ln], h.boxes.levels[ln]))
                return false;
        return true;
    };
    if (!at.always and same())
        return;
    DAMN_LOG_SCOPE(1, "load_balancer::record");

    // collective: every rank, the same levels
    // busy time per patch (its owner's) and per rank, summed / gathered over the ranks
    std::vector<std::vector<double>> busy(h.boxes.levels.size()), busy_rank(busy.size());
    for (std::size_t ln = 0; ln < h.boxes.levels.size(); ++ln)
    {
        static std::vector<damn::amr::Patch<opts.dimension>> const none;
        auto const& patches // the decomposition the work ran on
            = d.last and ln < d.last->levels.size() ? d.last->levels[ln].patches : none;
        busy[ln].assign(patches.size(), 0.);
        double mine = 0;
        if (ln < d.busy.size())
        {
            for (std::size_t i = 0; i < patches.size(); ++i)
                if (patches[i].rank == h.rank)
                    if (auto const it = d.busy[ln].find(load_balancer::key_of(patches[i].box));
                        it != d.busy[ln].end())
                        busy[ln][i] = it->second;
            for (auto const& [_, s] : d.busy[ln])
                mine += s;
        }
        busy_rank[ln].assign(static_cast<std::size_t>(h.n_ranks), 0.);
        busy_rank[ln][static_cast<std::size_t>(h.rank)] = mine;
        if (h.n_ranks > 1)
        {
            damn::comm::all_reduce(std::span{busy[ln]}, damn::comm::Op::sum);
            damn::comm::all_reduce(std::span{busy_rank[ln]}, damn::comm::Op::sum);
        }
    }
    auto const busy_steps = at.step - d.steps_then;
    d.busy.clear();
    d.steps_then = at.step;

    std::vector<std::vector<double>> weights(h.boxes.levels.size());
    for (std::size_t ln = 0; ln < h.boxes.levels.size(); ++ln)
    {
        std::vector<damn::core::Box<int, opts.dimension>> boxes;
        for (auto const& p : h.boxes.levels[ln].patches)
            boxes.push_back(p.box);
        auto& w = weights[ln];
        for (auto const& b : boxes)
            w.push_back(static_cast<double>(b.size()));
        models.visit(ln, [&](auto& model) {
            if constexpr (solver::is_hybrid_model_v<std::remove_cvref_t<decltype(model)>>)
                w = particle_weights(lb, h, models, static_cast<int>(ln), boxes);
        });
    }

    if (h.rank == 0)
    {
        auto const reach   = detail::reach<opts>();
        auto const metrics = damn::amr::metrics(h.boxes, h.topology, reach, weights);
        std::ostringstream os;
        os.precision(17);
        os << std::boolalpha;
        os << R"({"event":")" << at.event << R"(","t":)" << at.t << R"(,"step":)" << at.step
           << R"(,"domain":[)";
        detail::json_array(os, h.boxes.domain.lower.toArray());
        os << ',';
        detail::json_array(os, h.boxes.domain.upper.toArray());
        os << R"(],"periodic":)";
        detail::json_array(os, h.boxes.periodic);
        os << R"(,"ratio":)" << h.boxes.ratio << R"(,"dl":)";
        detail::json_array(os, at.cell_width);
        os << R"(,"interp":)" << opts.interp_order << R"(,"reach":)" << reach << R"(,"busy_steps":)"
           << busy_steps << R"(,"busy_push":)" << detail::busy_push<opts>();
        os << R"(,"nodes":)";
        std::vector<int> nodes;
        for (auto const& r : h.topology.ranks)
            nodes.push_back(r.node);
        detail::json_array(os, nodes);

        os << R"(,"levels":[)";
        for (std::size_t ln = 0; ln < h.boxes.levels.size(); ++ln)
        {
            auto const& m = metrics[ln];
            os << (ln ? "," : "") << R"({"level":)" << ln << R"(,"patches":[)";
            std::size_t ghost_box_cells = 0;
            bool first                  = true;
            for (auto const& p : h.boxes.levels[ln].patches)
            {
                os << (first ? "" : ",") << '[';
                detail::json_array(os, p.box.lower.toArray());
                os << ',';
                detail::json_array(os, p.box.upper.toArray());
                os << ',' << p.rank << ']';
                first = false;
                ghost_box_cells += damn::core::grow(p.box, reach).size() - p.box.size();
            }
            os << R"(],"weights":)";
            detail::json_array(os, weights[ln]);
            os << R"(,"metrics":{"cells":)" << m.cells << R"(,"smallest_patch":)"
               << m.smallest_patch << R"(,"imbalance":)" << m.imbalance() << R"(,"weight":)";
            detail::json_array(os, m.weight);
            os << R"(,"ghost_box_cells":)" << ghost_box_cells;
            os << R"(,"busy":)";
            detail::json_array(os, busy[ln]);
            os << R"(,"busy_rank":)";
            detail::json_array(os, busy_rank[ln]);
            os << R"(,"ghost_cells":)";
            detail::json_distances(os, m.ghost_cells);
            os << R"(,"coarse_cells":)";
            detail::json_distances(os, m.coarse_cells);
            os << "}}";
        }
        os << ']';

        if (d.last)
        {
            os << R"(,"migration":[)";
            auto const moves = damn::amr::migration(*d.last, h.boxes, h.topology);
            for (std::size_t i = 0; i < moves.size(); ++i)
            {
                os << (i ? "," : "") << R"({"level":)" << moves[i].level << R"(,"moved":)";
                detail::json_distances(os, moves[i].moved);
                os << R"(,"refined":)";
                detail::json_distances(os, moves[i].refined);
                os << '}';
            }
            os << ']';
        }
        os << "}\n";
        std::ofstream{d.path, std::ios::app} << os.str();
    }
    d.last = h.boxes;
}

} // namespace plamn::load_balancer

namespace plamn::load_balancer::detail
{

template<auto opts>
constexpr int reach()
{
    if constexpr (solver::Models<opts>::hybrid_on)
        return solver::HybridModel<opts>::Patch_t::field_ghost_width;
    else
        return solver::MHDModel<opts>::Patch_t::field_ghost_width;
}

template<auto opts>
constexpr bool busy_push()
{
    if constexpr (solver::Models<opts>::hybrid_on)
        return solver::HybridModel<opts>::Patch_t::per_patch_mover;
    else
        return false;
}

void json_array(std::ostream& os, auto const& values)
{
    os << '[';
    bool first = true;
    for (auto const& v : values)
    {
        os << (first ? "" : ",") << v;
        first = false;
    }
    os << ']';
}

void json_distances(std::ostream& os, auto const& counts)
{
    os << '{';
    for (std::size_t i = 0; i < counts.size(); ++i)
        os << (i ? "," : "") << '"' << damn::amr::to_string(static_cast<damn::amr::Distance>(i))
           << "\":" << counts[i];
    os << '}';
}

} // namespace plamn::load_balancer::detail

#endif // PLAMN_LOAD_BALANCER_RECORD_HPP
