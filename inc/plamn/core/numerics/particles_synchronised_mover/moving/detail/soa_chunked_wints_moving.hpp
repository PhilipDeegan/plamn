#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_WINTS_MOVING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_WINTS_MOVING_HPP

// SoAChunkedWinTS: tiles of SoAChunked particles over the patch's untiled fields (windows), each
//  tile pushed as SoAChunked's: doc/core/numerics/particles_synchronised_mover/moving/
//  particles_moving.md

#include "plamn/core/data/particles/mutators/chunked/on_device.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/def_moving.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/soa_chunked_moving.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/syncing/detail/def_syncing.hpp"
#include "plamn/core/utilities/grouped_weights.hpp"

#include "damn/core/exec/work_graph.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/suboptimal.hpp"

#include "mkn/kul/span.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <map>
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
    // the flat mover's sync is this backend's sync_level (the level's tiles at once)
    static constexpr bool syncs_level = true;
    // unified memory: the COPY push on the device (move_gpu_copy), its tiles' chunks
    static constexpr bool has_gpu_copy = !Super::cpu;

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
        static_assert(Super::cpu, "unified memory: move_gpu_copy");
        auto view = in.accessor[i];
        move_patch<mode>(in, view, boxings);
    }

    template<MultiBorisMode mode>
    static void move_rest(auto& in, auto const& boxings, auto const i)
    {
        if constexpr (Super::cpu)
        {
            auto view = in.accessor[i];
            move_patch<mode>(in, view, boxings);
        }
        else
            move_tiles_on_device_(in, boxings, i);
    }

    // COPY on the device: each tile's chunks pushed as copies, deposited (atomics, the patch's
    //  untiled fields) if they stay in the patch's non level ghost boxes
    template<MultiBorisMode mode>
    static void move_gpu_copy([[maybe_unused]] auto& in, [[maybe_unused]] auto const i)
    {
#if DAMN_HAVE_MKN_GPU
        using Deposit_t   = core::Interpolator<core::InterpolatorSpec{
            .dimension = dim, .interp_order = Layout_t::options.interp_order, .atomic = true}>;
        auto view         = in.accessor[i];
        auto [ions, em]   = view.args;
        auto const emv    = untiled_view(em);
        auto const layout = view.layout;
        auto const halfdt = in.mesh(layout.dx, in.dt);
        auto const ghostBox
            = damn::core::grow(layout.cells, Layout_t::options.particle_ghost_width);
        auto const nlgb = (*in.nlgb)[i];
        DAMN_SUBOPTIMAL("SoAChunkedWinTS device copy push: a launch per patch, a level's would do");
        auto& stream  = in.streamer.streams[i];
        std::size_t k = 0;
        for (auto& pop : ions)
        {
            double const coef1 = pop.charge() * (0.5 * in.dt / pop.mass());
            auto const rhop    = untiled_view(pop.particleDensity());
            auto const flux    = untiled_view(pop.flux());
            auto const deposit = [=] DAMN_ALL(auto const& p) {
                if (!isIn(p.iCell(), nlgb))
                    return;
                auto rho = rhop;
                auto F   = flux;
                Deposit_t{}.particleToMesh(p, rho, F, layout);
            };
            push_tiles_<ParticleType::Domain, /*ref=*/false>(
                stream, i, k, pop.domainParticles(), emv, layout, ghostBox, halfdt, coef1, deposit);
            push_tiles_<ParticleType::LevelGhost, /*ref=*/false>(
                stream, i, k++, pop.levelGhostParticles(), emv, layout, ghostBox, halfdt, coef1,
                deposit);
        }
#endif
    }

    // REF on the device: each tile's slots keyed (chunked::stayed, or its new cell's) for the
    //  sync (sync_patch)
    static void move_tiles_on_device_([[maybe_unused]] auto& in,
                                      [[maybe_unused]] auto const& boxings,
                                      [[maybe_unused]] auto const i)
    {
#if DAMN_HAVE_MKN_GPU
        DAMN_SUBOPTIMAL("SoAChunkedWinTS device push: a launch per patch, a level's would do");
        auto view           = in.accessor[i];
        auto [ions, em]     = view.args;
        auto const emv      = untiled_view(em);
        auto const layout   = view.layout;
        auto const ghostBox = boxings.at(view.patchID()).ghostBox;
        auto const halfdt   = in.mesh(layout.dx, in.dt);
        auto const none     = [] DAMN_ALL(auto const&) {};
        auto& stream        = in.streamer.streams[i];
        std::size_t k       = 0;
        for (auto& pop : ions)
        {
            double const coef1 = pop.charge() * (0.5 * in.dt / pop.mass());
            push_tiles_<ParticleType::Domain, /*ref=*/true>(
                stream, i, k, pop.domainParticles(), emv, layout, ghostBox, halfdt, coef1, none);
            push_tiles_<ParticleType::LevelGhost, /*ref=*/true>(
                stream, i, k++, pop.levelGhostParticles(), emv, layout, ghostBox, halfdt, coef1,
                none);
        }
#endif
    }

    // a tile set's tiles pushed on the device in one launch (Super's push_arrays_), with the
    //  tables of patch i's population k and this type: each launch of a push its own, reused by
    //  the next push (no allocation once grown) once this one's streams are done: every update
    //  ends with MultiBoris's StreamLauncher, which syncs its streams as it goes
    template<auto type, bool ref>
    static void push_tiles_(auto& stream, std::size_t const i, std::size_t const k, auto& particles,
                            auto const&... args)
    {
        static thread_local std::map<std::array<std::size_t, 3>, typename Super::PushTables> tables;
        auto& tiles = particles();
        Super::template push_arrays_<type, ref>(
            stream, tables[{i, k, static_cast<std::size_t>(type)}],
            [&](std::size_t const t) -> auto& { return tiles[t](); }, tiles.size(), args...);
    }

    // the post push sync over the level's tiles, on the push's graph (a tile writes only its
    //  own), a pass at a time: each tile's resettle keeps the crossers within its chunks, its halo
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
                PostMoveSyncCells const cells{boxings.at(view.patchID())};
                leave_tile_(pop_of(view), cells, g.tile[b], g.out_domain[b], g.out_ghost[b]);
            });
            g.graph.run([&](std::size_t const b, auto const&) { // arrivals from the outboxes
                auto view = accessor[g.patch[b]];
                PostMoveSyncCells const cells{boxings.at(view.patchID())};
                auto const p = g.patch[b];
                enter_tile_(pop_of(view), cells, g.tile[b], outboxes_(g.out_domain, g.first, p),
                            outboxes_(g.out_ghost, g.first, p), g.in_domain[b], g.in_ghost[b]);
            });
            for (std::size_t i = 0; i < accessor.size(); ++i) // each patch's own arrays
            {
                auto view = accessor[i];
                PostMoveSyncCells const cells{boxings.at(view.patchID())};
                leave_patch_(pop_of(view), cells, outboxes_(g.out_domain, g.first, i),
                             outboxes_(g.out_ghost, g.first, i),
                             g.in_domain[g.first[i]]); // its first box's scratch, done with
            }
        }
    }

    // sync_level of one patch on the host, its tiles one after another: after a device push
    //  (its keys made the host's crossers first)
    template<MoveSpec spec>
    static void sync_patch(auto& view, auto const& boxing)
    {
        DAMN_SUBOPTIMAL("SoAChunkedWinTS device sync: on the host, a patch's tiles in turn");
        PostMoveSyncCells const cells{boxing};
        auto& s = scratch_();
        for (auto& pop : std::get<0>(view.args))
        {
            auto const tiles = pop.domainParticles()().size();
            for (auto* v : {&s.out_domain, &s.out_ghost})
                v->resize(tiles);
            for (std::size_t t = 0; t < tiles; ++t)
            {
                chunked::crossers_from_keys(pop.domainParticles()()[t]());
                chunked::crossers_from_keys(pop.levelGhostParticles()()[t](),
                                            /*drop_leavers=*/true);
                leave_tile_(pop, cells, t, s.out_domain[t], s.out_ghost[t]);
            }
            std::span const od{s.out_domain.data(), tiles}, og{s.out_ghost.data(), tiles};
            for (std::size_t t = 0; t < tiles; ++t)
                enter_tile_(pop, cells, t, od, og, s.in_domain, s.in_ghost);
            leave_patch_(pop, cells, od, og, s.in_domain);
        }
    }

    // settle_level of one patch on the host, its tiles one pass at a time
    static void settle_patch(auto& view)
    {
        DAMN_SUBOPTIMAL("SoAChunkedWinTS device settle: on the host, a patch's tiles in turn");
        for (auto& pop : std::get<0>(view.args))
        {
            auto const tiles = pop.domainParticles()().size();
            auto const each  = [&](auto&& pass) {
                for (std::size_t t = 0; t < tiles; ++t)
                {
                    pass(pop.domainParticles(), t);
                    pass(pop.levelGhostParticles(), t);
                }
            };
            each([](auto& ps, auto const t) { expect_(ps, t); });
            each([](auto& ps, auto const t) { take_(ps, t); });
            each([](auto& ps, auto const t) { clear_(ps, t); });
            pop.domainParticles().on_appended();
            pop.levelGhostParticles().template on_appended<ParticleType::LevelGhost>();
        }
    }

    // after the domain deposit (which took the halos' particles where they are): each tile takes
    //  the chunks of the cells it owns from its neighbours' halos, on the push's graph, a pass at
    //  a time (a tile reads its neighbours' halos): room, copies, its own halo emptied. The next
    //  push starts with every halo empty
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
            each([](auto& ps, auto const t) { expect_(ps, t); });
            each([](auto& ps, auto const t) { take_(ps, t); });
            each([](auto& ps, auto const t) { clear_(ps, t); });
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

    // the settle's passes, each finished by every tile before the next
    static void expect_(auto& ps, std::size_t const t) { ps.expect_from_halos(t); }
    static void take_(auto& ps, std::size_t const t) { ps.take_from_halos(t); }
    static void clear_(auto& ps, std::size_t const t) { ps.clear_halos(t); }

    // the sync's passes. Tile t's crossers: those its keep cells keep within its chunks (its halo
    //  too) stay, the others to its outboxes (domain and level ghost apart: their fates differ)
    static void leave_tile_(auto& pop, auto const& cells, std::size_t const t, auto& od, auto& og)
    {
        od.clear(), og.clear();
        auto const to_d = [&](auto const& p) { od.push_back(p); };
        auto const to_g = [&](auto const& p) { og.push_back(p); };
        pop.domainParticles().resettle_tile(
            t, [&](auto const& c) { return cells.owned(c); }, to_d, to_d);
        pop.levelGhostParticles().resettle_tile(
            t, [&](auto const& c) { return cells.keep_level_ghost(c); }, to_g, to_g);
    }
    // tile t takes from its patch's outboxes those it owns
    static void enter_tile_(auto& pop, auto const& cells, std::size_t const t,
                            auto const& out_domain, auto const& out_ghost, auto& into_d,
                            auto& into_g)
    {
        auto& domain = pop.domainParticles();
        auto& ghosts = pop.levelGhostParticles();
        into_d.clear(), into_g.clear();
        for (auto const& out : out_domain)
            for (auto const& p : out)
                if (cells.owned(p.iCell()) and domain.tile_of(p.iCell()) == t)
                    into_d.push_back(p);
        for (auto const& out : out_ghost)
            for (auto const& p : out)
                if (cells.owned(p.iCell()) and domain.tile_of(p.iCell()) == t)
                    into_d.push_back(p);
                else if (cells.keep_level_ghost(p.iCell()) and ghosts.tile_of(p.iCell()) == t)
                    into_g.push_back(p);
        auto& dt = domain()[t]();
        dt.append_all(into_d);
        if (!dt.sorted())
            dt.template on_moved<ParticleType::Domain>();
        auto& gt = ghosts()[t]();
        gt.append_all(into_g);
        if (!gt.sorted())
            gt.template on_moved<ParticleType::LevelGhost>();
    }
    // the patch's leavers into its patch ghosts
    static void leave_patch_(auto& pop, auto const& cells, auto const& out_domain,
                             auto const& out_ghost, auto& into)
    {
        into.clear();
        for (auto const& out : out_domain)
            for (auto const& p : out)
                if (!cells.owned(p.iCell()) and cells.to_patch_ghost(p.iCell()))
                    into.push_back(p);
        for (auto const& out : out_ghost)
            for (auto const& p : out)
                if (!cells.owned(p.iCell()) and !cells.keep_level_ghost(p.iCell())
                    and cells.to_patch_ghost(p.iCell()))
                    into.push_back(p);
        pop.patchGhostParticles().append_all(into);
        pop.patchGhostParticles().template on_moved<ParticleType::PatchGhost>();
        pop.domainParticles().on_appended();
        pop.levelGhostParticles().template on_appended<ParticleType::LevelGhost>();
    }
    // patch p's boxes' outboxes
    static auto outboxes_(auto& outs, std::vector<std::size_t> const& first, std::size_t const p)
    {
        return std::span{outs.data() + first[p], first[p + 1] - first[p]};
    }

    // sync_patch's (the thread's): per tile its leavers, the arrivals of one tile at a time
    struct Scratch
    {
        std::vector<std::vector<Particle_t>> out_domain, out_ghost;
        std::vector<Particle_t> in_domain, in_ghost;
    };
    static Scratch& scratch_()
    {
        static thread_local Scratch scratch;
        return scratch;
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
