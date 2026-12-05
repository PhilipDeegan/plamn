#ifndef PLAMN_CORE_NUMERICS_PARTICLES_DEPOSITOR_PARTICLES_DEPOSITOR_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_DEPOSITOR_PARTICLES_DEPOSITOR_HPP

// deposits the moments (density, flux) of a level's ion populations from their particles, a
//  depositor per particle layout: doc/core/numerics/particles_depositor/particles_depositor.md

#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/interpolator/interpolating.hpp"
#include "plamn/core/numerics/moments/moments.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"

#include "damn/core/def.hpp"
#include "damn/core/exec/work_graph.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/memory/allocators.hpp"

#include "mkn/kul/span.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core
{
// host SoAChunked deposits a level's domain particles as one work graph (not exec.serial): its
//  patches the boxes, or (SoAChunkedWinTS) their tiles
template<DepositorSpec spec>
bool constexpr deposits_on_graph
    = spec.alloc == damn::AllocatorMode::CPU and !spec.exec.serial
      and (spec.layout == LayoutMode::SoAChunked or spec.layout == LayoutMode::SoAChunkedWinTS);

// a level's patches through Interpolating: a patch at a time on the calling thread, or (the
//  domain particles, deposits_on_graph) the patches as boxes of a damn::core::WorkGraph weighted
//  by particles a cell. Construct, then operator() deposits, join() waits (on the host, returning
//  from operator() is done)
template<DepositorSpec spec, typename Accessor_t>
class ParticlesDepositor
{
    using Layout_t                     = Accessor_t::Layout_t;
    static constexpr auto dim          = Layout_t::dimension;
    static constexpr auto interp_order = Layout_t::options.interp_order;
    using Interpolating_t              = DepositInterpolating<dim, interp_order, spec.alloc>;
    using Box_t                        = damn::core::Box<int, dim>;

public:
    explicit ParticlesDepositor(Accessor_t& accessor_)
        : accessor{accessor_}
    {
    }

    // the domain particles, the moments zeroed first: the accessor's level at once if it can
    //  (zero_moments), else each patch's
    template<ParticleType type>
        requires(type == ParticleType::Domain)
    ParticlesDepositor& operator()()
    {
        if constexpr (requires { accessor.zero_moments(); })
            accessor.zero_moments();
        else
            for (std::size_t i = 0; i < accessor.size(); ++i)
                resetMoments(std::get<0>(accessor[i].args));
        if constexpr (deposits_on_graph<spec>)
            return on_graph_();
        for_each_patch_([](auto& ions, auto const& layout) {
            depositParticles<ParticleType::Domain>(ions, layout, Interpolating_t{});
        });
        return *this;
    }

    // the level ghosts split from the coarser level at both ends of its step, weighted linearly
    //  in time: the old by 1 - alpha, the new by alpha
    template<ParticleType type>
        requires(type == ParticleType::LevelGhost)
    ParticlesDepositor& operator()(double const alpha)
    {
        for_each_patch_([&](auto& ions, auto const& layout) {
            Interpolating_t interpolate;
            for (auto& pop : ions)
            {
                interpolate.template particleToMesh<type>(pop.levelGhostParticlesOld(), layout,
                                                          pop.particleDensity(), pop.flux(),
                                                          1. - alpha);
                interpolate.template particleToMesh<type>(pop.levelGhostParticlesNew(), layout,
                                                          pop.particleDensity(), pop.flux(), alpha);
            }
        });
        return *this;
    }

    ParticlesDepositor& join() { return *this; }

    // the seconds each patch's deposit took in the last deposit (on the graph: its pieces',
    //  summed over the workers)
    MKN_KUL_FN_SIG_RET std::span<double const> seconds() const { return graph_().seconds; }

private:
    // what a deposit keeps between steps (a thread's: the pools deposit patches at once): the
    //  graph rebuilt every step without allocating once grown, each patch's time
    struct Graph
    {
        using Ions_t
            = std::remove_reference_t<decltype(std::get<0>(std::declval<Accessor_t&>()[0].args))>;

        damn::core::WorkGraph<dim> graph;
        std::vector<Box_t> boxes;
        std::vector<std::vector<double>> weights; // particles a cell, every population's
        std::vector<std::span<double const>> spans;
        std::vector<Ions_t*> ions;
        std::vector<Layout_t> layouts;
        std::vector<std::size_t> patch, tile; // box b's patch, and its tile (tiled particles)
        std::vector<double> seconds;          // a patch's
        // tiled particles: the weights nested, a patch's tiles a group sharing its fields. The
        //  layout kept while the tiling is (between regrids), the weights copied in each deposit
        std::vector<std::size_t> fanout, layout_fanout, leaves, leaves_now;
        std::shared_ptr<mkn::kul::NestedSpanLayout<2> const> layout;
        std::vector<double> nested;
    };
    static Graph& graph_()
    {
        static thread_local Graph graph;
        return graph;
    }

    // box b's domain particles of a population: its patch's array, or that array's tile
    static auto& box_particles_(auto& pop, std::size_t const tile)
    {
        if constexpr (is_tiled(spec.layout))
            return pop.domainParticles()()[tile]();
        else
            return pop.domainParticles();
    }

    // a box (a patch, or one of its tiles): its chunks' cells weighted by every population's
    //  particles
    void add_box_(Graph& g, auto& ions, auto const& layout, std::size_t const patch,
                  std::size_t const tile)
    {
        auto const b = g.boxes.size();
        if (g.weights.size() <= b)
            g.weights.resize(b + 1);
        auto const cells = box_particles_(*ions.begin(), tile).shell();
        auto& weights    = g.weights[b];
        weights.assign(cells.size(), 0);
        for (auto& pop : ions)
        {
            auto const& particles = box_particles_(pop, tile);
            DAMN_ASSERT(particles.sorted() and particles.shell() == cells);
            auto const* const sizes = particles.sizes_data(); // a chunk a cell, C order
            for (std::size_t c = 0; c < weights.size(); ++c)
                weights[c] += static_cast<double>(sizes[c]);
        }
        g.boxes.push_back(cells), g.spans.emplace_back(weights);
        g.ions.push_back(&ions), g.layouts.push_back(layout);
        g.patch.push_back(patch), g.tile.push_back(tile);
    }

    // the boxes' weights as a NestedSpanSet: a patch a group, its tiles the leaves
    static mkn::kul::NestedSpanSet<double const, 2> nested_weights_(Graph& g)
    {
        g.leaves_now.resize(g.spans.size());
        for (std::size_t b = 0; b < g.spans.size(); ++b)
            g.leaves_now[b] = g.spans[b].size();
        if (!g.layout or g.fanout != g.layout_fanout or g.leaves_now != g.leaves)
        {
            g.layout_fanout = g.fanout, g.leaves = g.leaves_now;
            g.layout = std::make_shared<mkn::kul::NestedSpanLayout<2> const>(
                std::array<std::vector<std::size_t>, 1>{g.fanout}, g.leaves);
        }
        g.nested.resize(g.layout->size());
        for (std::size_t b = 0; b < g.spans.size(); ++b)
            std::ranges::copy(g.spans[b], g.nested.begin() + g.layout->offset(1, b));
        return {g.nested.data(), g.layout};
    }

    ParticlesDepositor& on_graph_()
    {
        auto& g       = graph_();
        auto const np = accessor.size();
        g.boxes.clear(), g.spans.clear(), g.ions.clear(), g.layouts.clear();
        g.patch.clear(), g.tile.clear(), g.fanout.clear();
        for (std::size_t i = 0; i < np; ++i)
        {
            auto view  = accessor[i];
            auto& ions = std::get<0>(view.args);
            if constexpr (is_tiled(spec.layout))
            {
                auto const tiles = ions.begin()->domainParticles()().size();
                for (std::size_t t = 0; t < tiles; ++t)
                    add_box_(g, ions, view.layout, i, t);
                g.fanout.push_back(tiles);
            }
            else
                add_box_(g, ions, view.layout, i, 0);
        }
        g.seconds.assign(np, 0);

        // a particle's moments reach primal nodes: order 1 its cell's two, 2 and 3 one before
        //  and two after
        auto constexpr extent = interp_order == 1 ? damn::core::Extent::stencil(0, 1)
                                                  : damn::core::Extent::stencil(1, 2);
        damn::core::WorkGraphSetup const setup{.extent = extent};
        if constexpr (is_tiled(spec.layout))
            g.graph.build(g.boxes, nested_weights_(g), setup);
        else
            g.graph.build(g.boxes, g.spans, setup);
        g.graph.run([&](std::size_t const b, auto const& cells) {
            auto const t0 = std::chrono::steady_clock::now();
            Interpolating_t interpolate;
            for (auto& pop : *g.ions[b])
                interpolate.particleToMesh_cells(box_particles_(pop, g.tile[b]), g.layouts[b],
                                                 pop.particleDensity(), pop.flux(), cells, 1.);
            std::atomic_ref{g.seconds[g.patch[b]]}.fetch_add(
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                std::memory_order_relaxed);
        });
        return *this;
    }

    // fn(ions, layout) a patch at a time, each timed (seconds)
    void for_each_patch_(auto&& fn)
    {
        auto& seconds = graph_().seconds;
        seconds.assign(accessor.size(), 0);
        for (std::size_t i = 0; i < accessor.size(); ++i)
        {
            auto const t0 = std::chrono::steady_clock::now();
            auto view     = accessor[i];
            fn(std::get<0>(view.args), view.layout);
            seconds[i]
                = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
    }

    Accessor_t& accessor;
};

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_DEPOSITOR_PARTICLES_DEPOSITOR_HPP
