#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_WINTS_MOVING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_WINTS_MOVING_HPP

// SoAChunkedWinTS: tiles of SoAChunked particles over the patch's untiled fields (windows), each
//  tile pushed as SoAChunked's: doc/core/numerics/particles_synchronised_mover/moving/
//  particles_moving.md

#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/interpolator/interpolator.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/def_moving.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/soa_chunked_moving.hpp" // IWYU pragma: keep (the base backend)
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/syncing/detail/def_syncing.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/syncing/detail/soa_chunked_syncing_mkn.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/syncing/detail/soa_chunked_wints_syncing_mkn.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/exec/work_graph.hpp"
#include "damn/core/exec/work_graph_weights.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/logger.hpp"

#include "mkn/gpu.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core
{
template<LayoutMode layout, typename ModelAccessor, typename Interpolator>
struct MultiBorisBackend;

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
        static_assert(Super::cpu, "unified memory: move_level");
        auto view = in.accessor[i];
        move_patch<mode>(in, view, boxings);
    }

    // unified memory: the level's push in one launch (move_level), not per patch
    static constexpr bool moves_level = !Super::cpu;

    // the level's tile arrays (every patch's populations' domain and level ghost tiles) pushed on
    //  the device in one launch, each with its patch population's fields and coefficients. REF
    //  keys each slot (chunked::stayed, or its new cell's) for the sync (sync_level_on_device);
    //  COPY deposits (atomics, its patch's untiled fields) the copies staying in the patch's non
    //  level ghost boxes
    template<MultiBorisMode mode>
    static void move_level([[maybe_unused]] auto& in, [[maybe_unused]] auto const& boxings)
    {
#if DAMN_HAVE_MKN_GPU
        DAMN_LOG_SCOPE(3, "MultiBoris::chunked_wints::move_level");
        static constexpr bool ref = mode == MultiBorisMode::REF;
        using Level_t             = LevelPush_<std::remove_cvref_t<decltype(in)>>;
        static thread_local Level_t level;
        // the patches' streams' work done (the moments zeroed: COPY deposits into them), and the
        //  last push's, which read the tables
        mkn::gpu::sync();
        level.clear();
        for (std::size_t i = 0; i < in.accessor.size(); ++i)
        {
            auto view         = in.accessor[i];
            auto [ions, em]   = view.args;
            auto const layout = view.layout;
            auto const ghostBox
                = ref ? boxings.at(view.patchID()).ghostBox
                      : damn::core::grow(layout.cells, Layout_t::options.particle_ghost_width);
            detail::BoxSpan<dim> nlgb{};
            if constexpr (!ref)
            {
                auto const boxes = (*in.nlgb)[i];
                nlgb             = {boxes.data(), static_cast<std::uint32_t>(boxes.size())};
            }
            for (auto& pop : ions)
            {
                level.params.push_back(typename Level_t::Params{
                    untiled_view(em), layout, ghostBox, in.mesh(layout.dx, in.dt),
                    pop.charge() * (0.5 * in.dt / pop.mass()), untiled_view(pop.particleDensity()),
                    untiled_view(pop.flux()), nlgb});
                level.template add<ref>(pop.domainParticles(), /*level_ghost=*/false);
                level.template add<ref>(pop.levelGhostParticles(), /*level_ghost=*/true);
            }
        }
        level.template operator()<ref>();
#endif
    }

    template<MultiBorisMode mode>
    static void move_rest(auto& in, auto const& boxings, auto const i)
    {
        static_assert(Super::cpu, "unified memory: move_level");
        auto view = in.accessor[i];
        move_patch<mode>(in, view, boxings);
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

    // the level's sync after a device push of every patch (LevelSyncOnDevice): each particle
    //  that changed cell straight into the tile owning its new cell, a launch per step over every
    //  tile array of the level
    template<MoveSpec /*spec*/>
    static void sync_level_on_device(auto& accessor, auto const& boxings)
    {
        static_assert(!Super::cpu, "unified memory: host arrays sync with sync_level");
        using TileSet_t = std::remove_cvref_t<
            decltype(std::get<0>(accessor[0].args).begin()->domainParticles())>;
        static thread_local detail::LevelSyncOnDevice<TileSet_t> sync;
        sync.clear();
        for (std::size_t i = 0; i < accessor.size(); ++i)
        {
            auto view          = accessor[i];
            auto const& boxing = boxings.at(view.patchID());
            for (auto& pop : std::get<0>(view.args))
                sync.add(pop.domainParticles(), pop.levelGhostParticles(),
                         pop.patchGhostParticles(), boxing);
        }
        sync();
    }

    // after the domain deposit (which took the halos' particles where they are): each tile takes
    //  the chunks of the cells it owns from its neighbours' halos, on a graph of the accessor's
    //  tiles (a level's or a cluster's, whichever pushed last), a pass at a time (a tile reads its
    //  neighbours' halos): room, copies, its own halo emptied. The next push starts with every
    //  halo empty
    static void settle_level(auto& accessor) { settle_level_(accessor, settle_graph_(accessor)); }
    // settle_level as a callable (its graph built here, this thread's), to run on another thread
    //  while this one does other work
    static auto settler(auto accessor)
    {
        return [accessor, &g = settle_graph_(accessor)]() mutable { settle_level_(accessor, g); };
    }

private:
#if DAMN_HAVE_MKN_GPU
    // move_level's tables, in unified memory, kept between pushes (no allocation once grown)
    template<typename MultiBoris_mkn>
    struct LevelPush_
    {
        using View_t = decltype(std::declval<MultiBoris_mkn&>().accessor[0]);
        using Pop_t
            = std::remove_cvref_t<decltype(*std::get<0>(std::declval<View_t&>().args).begin())>;
        using Em_t = std::remove_cvref_t<decltype(std::get<1>(std::declval<View_t&>().args))>;

        // a patch population's: what its arrays' pushes read
        struct Params
        {
            decltype(untiled_view(std::declval<Em_t&>())) emv;
            Layout_t layout;
            Box_t ghostBox;
            decltype(std::declval<MultiBoris_mkn&>().mesh(std::declval<Layout_t&>().dx,
                                                          double{})) halfdt;
            double coef1;
            decltype(untiled_view(std::declval<Pop_t&>().particleDensity())) rho;
            decltype(untiled_view(std::declval<Pop_t&>().flux())) flux;
            detail::BoxSpan<dim> nlgb; // COPY: where a copy deposits
        };
        // an array: its chunks, its params, domain or level ghost (push_particle's type)
        struct Chunks : Super::PushChunks
        {
            std::uint32_t params;
            bool level_ghost;
        };
        template<auto v>
        struct constant_
        {
            constexpr auto operator()() const DAMN_ALL { return v; }
        };

        void clear() { params.clear(), table.clear(), array_of.clear(), blocks = 0; }

        // a tile set's tiles, with the last params added
        template<bool ref>
        void add(auto& tile_set, bool const level_ghost)
        {
            for (auto& tile : tile_set())
                if (auto& particles = tile(); particles.size() > 0)
                {
                    table.push_back(Chunks{Super::template push_chunks_of_<ref>(particles, blocks),
                                           static_cast<std::uint32_t>(params.size() - 1),
                                           level_ghost});
                    auto const n = (table.back().cells + 31) / 32;
                    array_of.insert(array_of.end(), n,
                                    static_cast<std::uint32_t>(table.size() - 1));
                    blocks += n;
                }
        }

        template<bool ref>
        void operator()() const
        {
            using Deposit_t = core::Interpolator<core::InterpolatorSpec{
                .dimension = dim, .interp_order = Layout_t::options.interp_order, .atomic = true}>;
            using Boxes_t   = detail::DeviceSyncCells<dim, detail::BoxSpan<dim>>;
            struct Arrays
            {
                Chunks const* table;
                std::uint32_t const* array_of;
                std::pair<Chunks const&, std::size_t> operator()(std::size_t const b) const DAMN_ALL
                {
                    auto const& a = table[array_of[b]];
                    return {a, b - a.first_block};
                }
            };
            auto const* const P = params.data();
            auto const push
                = [=] DAMN_ALL(Chunks const& a, std::size_t const c, std::size_t const lane) {
                      auto const& q      = P[a.params];
                      auto const deposit = [&](auto const& p) {
                          if constexpr (!ref)
                          {
                              if (!Boxes_t::in_any(p.iCell(), q.nlgb))
                                  return;
                              auto rho = q.rho;
                              auto F   = q.flux;
                              Deposit_t{}.particleToMesh(p, rho, F, q.layout);
                          }
                      };
                      auto const one = [&](auto const type) {
                          return Super::template push_chunk_<type(), ref>(
                              a, c, lane, q.emv, q.layout, q.ghostBox, q.halfdt, q.coef1, deposit);
                      };
                      return a.level_ghost ? one(constant_<ParticleType::LevelGhost>{})
                                           : one(constant_<ParticleType::Domain>{});
                  };
            Super::template push_blocks_<ref>(blocks, Arrays{table.data(), array_of.data()}, push);
        }

        damn::core::gpu::Vec_t<Params> params;
        damn::core::gpu::Vec_t<Chunks> table;
        damn::core::gpu::Vec_t<std::uint32_t> array_of; // per block, its array in table
        std::size_t blocks = 0;
    };
#endif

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

    // what a push keeps between steps (the thread's): the graph rebuilt without allocating once
    //  grown, the weights' layout kept while the tiling is
    struct Graph
    {
        damn::core::WorkGraph<dim> graph;
        std::vector<Box_t> boxes;
        std::vector<std::vector<double>> weights; // a tile's, a cell's walk and particles
        std::vector<std::size_t> patch, tile;     // box b's
        std::vector<std::size_t> fanout; // per patch, its tiles: a group sharing its fields
        damn::core::GroupedWeights grouped;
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
    // the settle's graph over the accessor's tiles: its passes each a whole run, no tile waits.
    //  The thread's last push's when it pushed the same tiles (the level's step, no clusters)
    static Graph& settle_graph_(auto& accessor)
    {
        static thread_local Graph g;
        g.boxes.clear(), g.patch.clear(), g.tile.clear(), g.fanout.clear();
        auto const same
            = [&](Graph const& push) { return push.boxes == g.boxes and push.fanout == g.fanout; };
        std::size_t b = 0;
        for (std::size_t i = 0; i < accessor.size(); ++i)
        {
            auto view        = accessor[i];
            auto& ions       = std::get<0>(view.args);
            auto const tiles = ions.begin()->domainParticles()().size();
            for (std::size_t t = 0; t < tiles; ++t, ++b)
            {
                g.boxes.push_back(ions.begin()->domainParticles()()[t]().shell());
                g.patch.push_back(i), g.tile.push_back(t);
            }
            g.fanout.push_back(tiles);
        }
        if (auto& push = graph_(); same(push))
            return push;
        if (g.weights.size() < b)
            g.weights.resize(b);
        for (std::size_t k = 0; k < b; ++k)
            g.weights[k].assign(g.boxes[k].size(), 1.);
        if (!g.boxes.empty())
            g.graph.build(g.boxes,
                          g.grouped(g.fanout, g.boxes.size(),
                                    [&](std::size_t const k) {
                                        return std::span<double const>{g.weights[k]};
                                    }),
                          damn::core::WorkGraphSetup{.extent = damn::core::Extent::point()},
                          /*workers: no cuts=*/1);
        return g;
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
