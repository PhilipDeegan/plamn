#ifndef PLAMN_LOAD_BALANCER_WEIGHTS_HPP
#define PLAMN_LOAD_BALANCER_WEIGHTS_HPP

// a hybrid level's boxes' load balancing weights, summed over the ranks (collective)

// IWYU pragma: no_forward_declare damn::amr::Patch
// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy
// IWYU pragma: no_forward_declare plamn::solver::Models
// IWYU pragma: no_forward_declare plamn::load_balancer::LoadBalancer
// IWYU pragma: no_include "damn/amr/inter_level.hpp"
// IWYU pragma: no_include "damn/amr/keep_partition.hpp"

#include "plamn/solver/hybrid/level.hpp"
#include "plamn/solver/hybrid/patches.hpp"
#include "plamn/solver/models.hpp"

#include "plamn/load_balancer/load_balancer.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/hierarchy.hpp" // IWYU pragma: keep (Patch: the others forward declare it)
#include "damn/comm/def.hpp"
#include "damn/comm/reduce.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/logger.hpp"

#include "phlop/timing/scope.hpp"

#include <cstddef>
#include <format>
#include <memory>
#include <span>
#include <vector>


namespace plamn::load_balancer
{

// before any particle is made: a box's particles to be (populated cells: density above each
//  population's cutoff), plus its cells for the field work. Each rank evaluates its share of the
//  boxes. sim: the input's simulation; layout_of(ln, box): the hybrid patch layout over a box of
//  level ln
template<auto opts>
std::vector<double> box_weights(damn::amr::cartesian::Hierarchy<opts.dimension> const& h,
                                solver::Models<opts>& models, auto const& sim, int ln,
                                std::vector<damn::core::Box<int, opts.dimension>> const& boxes,
                                auto&& layout_of);
// once running: the particles each box (level ln's cells) holds now, as nppc load balancing
//  counts them (cells for mode homogeneous). A level being made or regridded: its old particles
//  where it was, the coarser level's under the rest times the split. Each rank counts its
//  patches'
template<auto opts>
std::vector<double>
particle_weights(LoadBalancer<opts.dimension>& lb,
                 damn::amr::cartesian::Hierarchy<opts.dimension>& h, solver::Models<opts>& models,
                 int ln, std::vector<damn::core::Box<int, opts.dimension>> const& boxes);



template<auto opts>
std::vector<double> box_weights(damn::amr::cartesian::Hierarchy<opts.dimension> const& h,
                                solver::Models<opts>& models, auto const& sim, int const ln,
                                std::vector<damn::core::Box<int, opts.dimension>> const& boxes,
                                auto&& layout_of)
{
    auto const count = solver::hybrid::initial_particle_counter(models.hybrid, sim);
    std::vector<double> weights(boxes.size(), 0.);
    for (std::size_t k = static_cast<std::size_t>(h.rank); k < boxes.size();
         k += static_cast<std::size_t>(h.n_ranks))
    {
        double w = static_cast<double>(boxes[k].size()); // field work, a particle's worth a cell
        // a refined level's particles are split from the coarser level's: the box (whole coarser
        //  cells) holds the children of the coarse cells under it, as many leaving a fine cell
        //  for a neighbour as entering it (exact but at the level's edges): the coarse box's
        //  particles (populated cells: density above each population's cutoff) times the
        //  children per particle
        auto const count_ln = ln > 0 ? ln - 1 : ln;
        auto const box      = ln > 0 ? damn::core::coarsen(boxes[k], h.boxes.ratio) : boxes[k];
        double const per    = ln > 0 ? static_cast<double>(opts.nbRefinedPart) : 1.;
        weights[k]          = w + per * count(layout_of(count_ln, box));
    }
    if (h.n_ranks > 1)
        damn::comm::all_reduce(std::span{weights}, damn::comm::Op::sum);
    return weights;
}

template<auto opts>
std::vector<double> particle_weights(LoadBalancer<opts.dimension>& lb,
                                     damn::amr::cartesian::Hierarchy<opts.dimension>& h,
                                     solver::Models<opts>& models, int const ln,
                                     std::vector<damn::core::Box<int, opts.dimension>> const& boxes)
{
    DAMN_LOG_SCOPE(1, "load_balancer::particle_weights");
    std::vector<double> weights(boxes.size(), 0.);
    if (lb.spec.mode == "homogeneous")
    {
        for (std::size_t b = 0; b < boxes.size(); ++b)
            weights[b] = static_cast<double>(boxes[b].size());
        return weights;
    }

    auto const fine  = static_cast<std::size_t>(ln);
    auto const level = [&](std::size_t const l) {
        return solver::hybrid::HybridLevel<opts>{h, models, lb.log, l};
    };
    // the level's own particles, where it is
    if (fine < h.levels.size())
        solver::hybrid::add_particles(models.hybrid, level(fine), boxes, weights);
    // where it is not (yet): the coarser level's particles, split
    if (ln > 0)
        solver::hybrid::add_split_particles(models.hybrid, level(fine - 1), boxes, h.boxes.ratio,
                                            fine < h.levels.size()
                                                ? h.boxes.levels[ln].patches
                                                : std::vector<damn::amr::Patch<opts.dimension>>{},
                                            weights);
    if (h.n_ranks > 1)
        damn::comm::all_reduce(std::span{weights}, damn::comm::Op::sum);
    return weights;
}

} // namespace plamn::load_balancer

#endif // PLAMN_LOAD_BALANCER_WEIGHTS_HPP
