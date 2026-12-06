#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_WINTS_MOVING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_WINTS_MOVING_HPP

// SoAChunkedWinTS: tiles of SoAChunked particles over the patch's untiled fields (windows), each
//  tile pushed as SoAChunked's: doc/core/numerics/particles_synchronised_mover/moving/
//  particles_moving.md

#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/def_moving.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/soa_chunked_moving.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/syncing/detail/def_syncing.hpp"
#include "plamn/core/utilities/grouped_weights.hpp"

#include "damn/core/exec/work_graph.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/logger.hpp"

#include "mkn/kul/span.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <memory>
#include <span>
#include <tuple>
#include <vector>

namespace plamn::core
{

template<typename ModelAccessor, typename Interpolator>
struct MultiBorisBackend<LayoutMode::SoAChunkedWinTS, ModelAccessor, Interpolator>
    : public MultiBorisBackend<LayoutMode::SoAChunked, ModelAccessor, Interpolator>
{
    using Super        = MultiBorisBackend<LayoutMode::SoAChunked, ModelAccessor, Interpolator>;
    using MultiBoris_t = Super::MultiBoris_t;
    using Layout_t     = Super::Layout_t;
    static constexpr auto dim = Super::dim;
    using Box_t               = damn::core::Box<int, dim>;
    using Particle_t          = Super::Particle_t;
    static_assert(Super::cpu, "SoAChunkedWinTS: host memory");
    // the flat mover's sync is this backend's sync_level (the level's tiles at once)
    static constexpr bool syncs_level = true;

    // the level's tiles as one work graph (damn::core::WorkGraph), a patch's tiles a group sharing
    //  its fields: REF writes only each tile's particles (no tile waits), COPY deposits (a
    //  patch's tiles ordered where their deposits meet). A tile is one piece: its push records
    //  its own crossers
    template<MultiBorisMode mode>
    static void move_pooled(MultiBoris_t& in, auto const& boxings)
    {
        DAMN_LOG_SCOPE(3, "MultiBoris::chunked_wints::move_pooled");
        auto& g = graph_();
        g.boxes.clear(), g.patch.clear(), g.tile.clear(), g.fanout.clear();
        std::size_t b = 0;
        for (std::size_t i = 0; i < in.accessor.size(); ++i)
        {
            auto view        = in.accessor[i];
            auto& ions       = std::get<0>(view.args);
            auto const tiles = ions.begin()->domainParticles()().size();
            for (std::size_t t = 0; t < tiles; ++t, ++b)
            {
                auto const cells = ions.begin()->domainParticles()()[t]().shell();
                if (g.weights.size() <= b)
                    g.weights.resize(b + 1);
                auto& weights = g.weights[b];
                weights.assign(cells.size(), 0);
                for (auto& pop : ions)
                {
                    auto& domain = pop.domainParticles()()[t]();
                    if (!domain.sorted()) // appended to since: a slot's cell its chunk's
                        domain.sort();
                    auto const* const sizes = domain.sizes_data();
                    for (std::size_t c = 0; c < weights.size(); ++c)
                        weights[c] += 1. + static_cast<double>(sizes[c]); // + the cell's walk
                }
                g.boxes.push_back(cells), g.patch.push_back(i), g.tile.push_back(t);
            }
            g.fanout.push_back(tiles);
        }

        static constexpr bool copy = mode == MultiBorisMode::COPY;
        auto constexpr extent      = !copy ? damn::core::Extent::point()
                                     : Layout_t::options.interp_order == 1
                                         ? damn::core::Extent::stencil(0, 1)
                                         : damn::core::Extent::stencil(1, 2);
        g.graph.build(
            g.boxes,
            g.grouped(g.fanout, g.boxes.size(),
                      [&](std::size_t const b) { return std::span<double const>{g.weights[b]}; }),
            damn::core::WorkGraphSetup{.extent = extent},
            /*workers: no cuts=*/1);
        g.graph.run([&](std::size_t const box, auto const&) {
            auto view          = in.accessor[g.patch[box]];
            auto [ions, em]    = view.args;
            auto const& layout = view.layout;
            auto const& boxing = boxings.at(view.patchID());
            auto const halfdt  = in.mesh(layout.dx, in.dt);
            auto const t       = g.tile[box];
            for (auto& pop : ions)
            {
                double const coef1 = pop.charge() * (0.5 * in.dt / pop.mass());
                Super::template batched<ParticleType::Domain, mode>(
                    pop.domainParticles()()[t](), pop, em, layout, boxing, halfdt, coef1);
                Super::template batched<ParticleType::LevelGhost, mode>(
                    pop.levelGhostParticles()()[t](), pop, em, layout, boxing, halfdt, coef1);
            }
        });
    }

    template<MultiBorisMode mode>
    static void move_cpu_copy(auto& in, auto const& boxings, auto const i)
    {
        auto view = in.accessor[i];
        move_patch<mode>(in, view, boxings);
    }

    template<MultiBorisMode mode>
    static void move_rest(auto& in, auto const& boxings, auto const i)
    {
        auto view = in.accessor[i];
        move_patch<mode>(in, view, boxings);
    }

    // the post push sync over the level's tiles, on the push's graph (a tile writes only its
    //  own), a pass at a time: each tile's resettle keeps the crossers within its chunks, its ring
    //  too (a crosser into a neighbour tile's cell stays there until settle_level, after the
    //  deposit), the others to its outboxes (domain and level ghost apart: their fates differ);
    //  each tile takes from its patch's outboxes those it owns; the patch's leavers into its
    //  patch ghosts. The fates are post_move_sync's (PostMoveSyncCells)
    template<MoveSpec spec>
    static void sync_level(auto& accessor, auto const& boxings)
    {
        DAMN_LOG_SCOPE(3, "MultiBoris::chunked_wints::sync_level");
        auto& g          = graph_();
        auto const boxes = g.boxes.size();
        for (auto* v : {&g.out_domain, &g.out_ghost, &g.in_domain, &g.in_ghost})
            if (v->size() < boxes)
                v->resize(boxes);
        g.first.assign(g.fanout.size() + 1, 0); // patch i's boxes: [first[i], first[i + 1])
        for (std::size_t i = 0; i < g.fanout.size(); ++i)
            g.first[i + 1] = g.first[i] + g.fanout[i];

        auto const pops = std::get<0>(accessor[0].args).size();
        for (std::size_t k = 0; k < pops; ++k)
        {
            auto const pop_of = [&](auto& view) -> auto& {
                return *std::next(std::get<0>(view.args).begin(), static_cast<std::ptrdiff_t>(k));
            };
            g.graph.run([&](std::size_t const b, auto const&) { // each tile's crossers
                auto view = accessor[g.patch[b]];
                auto& pop = pop_of(view);
                PostMoveSyncCells const cells{boxings.at(view.patchID())};
                auto const t = g.tile[b];
                auto& od     = g.out_domain[b];
                auto& og     = g.out_ghost[b];
                od.clear(), og.clear();
                auto const to_d = [&](auto const& p) { od.push_back(p); };
                auto const to_g = [&](auto const& p) { og.push_back(p); };
                pop.domainParticles().resettle_tile(
                    t, [&](auto const& c) { return cells.owned(c); }, to_d, to_d);
                pop.levelGhostParticles().resettle_tile(
                    t, [&](auto const& c) { return cells.keep_level_ghost(c); }, to_g, to_g);
            });
            g.graph.run([&](std::size_t const b, auto const&) { // arrivals from the outboxes
                auto view = accessor[g.patch[b]];
                auto& pop = pop_of(view);
                PostMoveSyncCells const cells{boxings.at(view.patchID())};
                auto& domain  = pop.domainParticles();
                auto& ghosts  = pop.levelGhostParticles();
                auto const t  = g.tile[b];
                auto& into_d  = g.in_domain[b];
                auto& into_g  = g.in_ghost[b];
                auto const& f = g.first;
                into_d.clear(), into_g.clear();
                for (auto s = f[g.patch[b]]; s < f[g.patch[b] + 1]; ++s)
                {
                    for (auto const& p : g.out_domain[s])
                        if (cells.owned(p.iCell()) and domain.tile_of(p.iCell()) == t)
                            into_d.push_back(p);
                    for (auto const& p : g.out_ghost[s])
                        if (cells.owned(p.iCell()) and domain.tile_of(p.iCell()) == t)
                            into_d.push_back(p);
                        else if (cells.keep_level_ghost(p.iCell())
                                 and ghosts.tile_of(p.iCell()) == t)
                            into_g.push_back(p);
                }
                auto& dt = domain()[t]();
                dt.append_all(into_d);
                if (!dt.sorted())
                    dt.template on_moved<ParticleType::Domain>();
                auto& gt = ghosts()[t]();
                gt.append_all(into_g);
                if (!gt.sorted())
                    gt.template on_moved<ParticleType::LevelGhost>();
            });
            for (std::size_t i = 0; i < accessor.size(); ++i) // each patch's own arrays
            {
                auto view = accessor[i];
                auto& pop = pop_of(view);
                PostMoveSyncCells const cells{boxings.at(view.patchID())};
                auto& into = g.in_domain[g.first[i]]; // its first box's scratch, done with
                into.clear();
                for (auto s = g.first[i]; s < g.first[i + 1]; ++s)
                {
                    for (auto const& p : g.out_domain[s])
                        if (!cells.owned(p.iCell()) and cells.to_patch_ghost(p.iCell()))
                            into.push_back(p);
                    for (auto const& p : g.out_ghost[s])
                        if (!cells.owned(p.iCell()) and !cells.keep_level_ghost(p.iCell())
                            and cells.to_patch_ghost(p.iCell()))
                            into.push_back(p);
                }
                pop.patchGhostParticles().append_all(into);
                pop.patchGhostParticles().template on_moved<ParticleType::PatchGhost>();
                pop.domainParticles().on_appended();
                pop.levelGhostParticles().template on_appended<ParticleType::LevelGhost>();
            }
        }
    }

    // after the domain deposit (which took the rings' particles where they are): each tile takes
    //  the chunks of the cells it owns from its neighbours' rings, on the push's graph, a pass at
    //  a time (a tile reads its neighbours' rings): room, copies, its own ring emptied. The next
    //  push starts with every ring empty
    static void settle_level(auto& accessor) { settle_level_(accessor, graph_()); }
    // settle_level of this thread's push (its graph, bound here) as a callable, to run on another
    //  thread while this one does other work
    static auto settler(auto accessor)
    {
        return [accessor, &g = graph_()]() mutable { settle_level_(accessor, g); };
    }

private:
    struct Graph;
    static void settle_level_(auto& accessor, Graph& g)
    {
        DAMN_LOG_SCOPE(3, "MultiBoris::chunked_wints::settle_level");
        if (g.boxes.empty() or accessor.size() == 0)
            return;
        auto const pops = std::get<0>(accessor[0].args).size();
        for (std::size_t k = 0; k < pops; ++k)
        {
            auto const each = [&](auto&& fn) {
                g.graph.run([&](std::size_t const b, auto const&) {
                    auto view = accessor[g.patch[b]];
                    auto& pop = *std::next(std::get<0>(view.args).begin(),
                                           static_cast<std::ptrdiff_t>(k));
                    fn(pop.domainParticles(), g.tile[b]);
                    fn(pop.levelGhostParticles(), g.tile[b]);
                });
            };
            each([](auto& ps, auto const t) { ps.expect_from_rings(t); });
            each([](auto& ps, auto const t) { ps.take_from_rings(t); });
            each([](auto& ps, auto const t) { ps.clear_rings(t); });
        }
        for (std::size_t i = 0; i < accessor.size(); ++i)
        {
            auto view = accessor[i];
            for (auto& pop : std::get<0>(view.args))
            {
                pop.domainParticles().on_appended();
                pop.levelGhostParticles().template on_appended<ParticleType::LevelGhost>();
            }
        }
    }

    // what a push keeps between steps (the thread's): the graph rebuilt without allocating once
    //  grown, the weights' layout kept while the tiling is
    struct Graph
    {
        damn::core::WorkGraph<dim> graph;
        std::vector<Box_t> boxes;
        std::vector<std::vector<double>> weights; // a tile's, a cell's walk and particles
        std::vector<std::size_t> patch, tile;     // box b's
        std::vector<std::size_t> fanout; // per patch, its tiles: a group sharing its fields
        GroupedWeights grouped;
        // the sync's: per box its leavers (domain, level ghost) and its arrivals, patches' first
        //  boxes
        std::vector<std::vector<Particle_t>> out_domain, out_ghost, in_domain, in_ghost;
        std::vector<std::size_t> first;
    };
    static Graph& graph_()
    {
        static thread_local Graph graph;
        return graph;
    }

public:
    // each tile's particles on lanes (SoAChunked's batched), with the patch's fields and layout
    template<MultiBorisMode mode>
    static void move_patch(auto& in, auto& view, auto const& boxings)
    {
        DAMN_LOG_SCOPE(3, "MultiBoris::chunked_wints::move_patch");
        auto [ions, em]    = view.args;
        auto const& layout = view.layout;
        auto const& boxing = boxings.at(view.patchID());
        auto const halfdt  = in.mesh(layout.dx, in.dt);

        for (auto& pop : ions)
        {
            double const coef1 = pop.charge() * (0.5 * in.dt / pop.mass());
            for (auto& tile : pop.domainParticles()())
                Super::template batched<ParticleType::Domain, mode>(tile(), pop, em, layout, boxing,
                                                                    halfdt, coef1);
            for (auto& tile : pop.levelGhostParticles()())
                Super::template batched<ParticleType::LevelGhost, mode>(tile(), pop, em, layout,
                                                                        boxing, halfdt, coef1);
        }
    }
};

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_WINTS_MOVING_HPP
