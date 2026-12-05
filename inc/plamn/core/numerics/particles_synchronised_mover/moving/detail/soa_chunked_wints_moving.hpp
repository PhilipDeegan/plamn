#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_WINTS_MOVING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_WINTS_MOVING_HPP

// SoAChunkedWinTS: tiles of SoAChunked particles over the patch's untiled fields (windows), each
//  tile pushed as SoAChunked's: doc/core/numerics/particles_synchronised_mover/moving/
//  particles_moving.md

#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/def_moving.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/soa_chunked_moving.hpp"

#include "damn/core/exec/work_graph.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/logger.hpp"

#include "mkn/kul/span.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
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
    static_assert(Super::cpu, "SoAChunkedWinTS: host memory");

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
        g.graph.build(g.boxes, nested_weights_(g), damn::core::WorkGraphSetup{.extent = extent},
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

private:
    // what a push keeps between steps (the thread's): the graph rebuilt without allocating once
    //  grown, the weights' layout kept while the tiling is
    struct Graph
    {
        damn::core::WorkGraph<dim> graph;
        std::vector<Box_t> boxes;
        std::vector<std::vector<double>> weights; // a tile's, a cell's walk and particles
        std::vector<std::size_t> patch, tile;     // box b's
        std::vector<std::size_t> fanout, layout_fanout, leaves, leaves_now;
        std::shared_ptr<mkn::kul::NestedSpanLayout<2> const> layout;
        std::vector<double> nested;
    };
    static Graph& graph_()
    {
        static thread_local Graph graph;
        return graph;
    }

    // the tiles' weights as a NestedSpanSet: a patch a group, its tiles the leaves
    static mkn::kul::NestedSpanSet<double const, 2> nested_weights_(Graph& g)
    {
        g.leaves_now.resize(g.boxes.size());
        for (std::size_t b = 0; b < g.boxes.size(); ++b)
            g.leaves_now[b] = g.boxes[b].size();
        if (!g.layout or g.fanout != g.layout_fanout or g.leaves_now != g.leaves)
        {
            g.layout_fanout = g.fanout, g.leaves = g.leaves_now;
            g.layout = std::make_shared<mkn::kul::NestedSpanLayout<2> const>(
                std::array<std::vector<std::size_t>, 1>{g.fanout}, g.leaves);
        }
        g.nested.resize(g.layout->size());
        for (std::size_t b = 0; b < g.boxes.size(); ++b)
            std::ranges::copy(g.weights[b], g.nested.begin() + g.layout->offset(1, b));
        return {g.nested.data(), g.layout};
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
