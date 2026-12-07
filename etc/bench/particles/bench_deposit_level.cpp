// a level's host domain deposit timed one way a process: the case is <layout> <how>,
//    AoSMapped serial|pools   its solver path: the patches one after another, or a patch a
//                             pool round robin (damn's ThreadPool, per_patch_threaded)
//    SoAChunked serial|pools  the same, through Interpolating's per patch deposit
//    SoAChunked graph         its solver path: the level's patches as one damn::core::WorkGraph
//                             (core::ParticlesDepositor) on the graph workers
//    SoAChunkedWinTS serial|pools|graph  the same, its tiles the graph's boxes (a patch's
//                             tiles a group sharing its fields: DAMN_TILING_MAX_TILE_SIZE, 10)
//  The first patch holds PLAMN_HEAVY times the others' particles a cell: the uneven load a
//  patch a thread waits on. Every way zeroes the moments first (the graph's depositor: each
//  patch's, serially, as this accessor has no level zero). Each case is deposited once untimed
//  first (the warm up), then
//  PLAMN_REPEATS times: the fastest and the median printed, and the moments summed over the
//  level (the same every way, up to the order of the sums). etc/bench/particles/
//  bench_deposit_level.sh runs every case in its own process, pinned to the physical cores.
//
//   mkn build -p bench_deposit_level -dKO -g 0 -x res/mkn/mpi [-a -DPLAMN_BENCH_DIM=2]
//   mkn run -p bench_deposit_level -a "SoAChunked graph"
//
// env: PLAMN_LEVEL (the level's cells a side, 48), PLAMN_CELLS (a patch's, 16: 3^dim patches;
//  24 and 4: 6^3 patches, many small ones), PLAMN_PPC (50),
//  PLAMN_HEAVY (4), PLAMN_THREADS (8: the pools, or the graph's threads with the calling one),
//  PLAMN_REPEATS (10), PLAMN_SEED

#include "plamn/core/data/particles/appending/particles_appending.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/movers/def_movers.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/amr/resources_manager/test_resources_manager_fixtures.hpp"
#include "tst/plamn/core/data/electromag/test_electromag_fixtures.hpp"
#include "tst/plamn/core/data/grid/test_layout_fixtures.hpp"
#include "tst/plamn/core/data/ion_population/test_ion_population_fixtures.hpp"
#include "tst/plamn/core/data/particles/test_particles.hpp"

#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/exec/work_graph.hpp"
#include "damn/core/geometry/box.hpp"

#include "mkn/kul/env.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#ifndef PLAMN_BENCH_DIM
#define PLAMN_BENCH_DIM 3
#endif

namespace plamn::core::bench
{
auto static const level   = mkn::kul::env::get_as("PLAMN_LEVEL", int{48});
auto static const cells   = mkn::kul::env::get_as("PLAMN_CELLS", int{16});
auto static const ppc     = mkn::kul::env::get_as("PLAMN_PPC", std::size_t{50});
auto static const heavy   = mkn::kul::env::get_as("PLAMN_HEAVY", std::size_t{4});
auto static const threads = mkn::kul::env::get_as("PLAMN_THREADS", std::size_t{8});
auto static const repeats = mkn::kul::env::get_as("PLAMN_REPEATS", std::size_t{10});
auto static const seed    = mkn::kul::env::get_as("PLAMN_SEED", int{1067});

template<auto layout_mode>
struct Level
{
    auto constexpr static dim  = std::size_t{PLAMN_BENCH_DIM};
    auto constexpr static opts = SimOpts{.dimension = dim, .layout_mode = layout_mode};

    using CoreTypes   = PLAMN_Types<opts>::Hybrid;
    using Layout_t    = CoreTypes::Layout_t;
    using Ions_t      = UsableIons_t<opts>;
    using EM_t        = UsableElectromag<TensorFieldOptions<CoreTypes>{}>;
    using Patch_t     = test::HybridPatch<Ions_t, EM_t>;
    using Particles_t = Patch_t::Model_t::particles_type;
    using AoS_t       = ParticlesAoS<dim>;
    using Box_t       = damn::core::Box<int, dim>;

    // the level's box, from 0, cut into patches of cells a side (the last ones smaller)
    Level()
    {
        std::vector<Box_t> boxes{
            Box_t{mkn::kul::ConstArray<int, dim>(0), mkn::kul::ConstArray<int, dim>(level - 1)}};
        for (std::size_t d = 0; d < dim; ++d)
        {
            std::vector<Box_t> cut;
            for (auto const& b : boxes)
                for (int lo = b.lower[d]; lo <= b.upper[d]; lo += cells)
                {
                    auto c     = b;
                    c.lower[d] = lo;
                    c.upper[d] = std::min(lo + cells - 1, b.upper[d]);
                    cut.push_back(c);
                }
            boxes = std::move(cut);
        }
        patches.reserve(boxes.size());
        for (std::size_t i = 0; i < boxes.size(); ++i)
        {
            Layout_t const layout = *TestLayout<Layout_t>{boxes[i]};
            Ions_t ions{layout, "protons"};
            auto ps = make_particles<AoS_t>(layout);
            add_particles(ps, boxes[i], i == 0 ? heavy * ppc : ppc);
            delta_disperse(ps, seed + static_cast<int>(i));
            vary_velocity(ps, -6, 6, seed + static_cast<int>(i));
            auto& domain = ions.populations[0].particles.domain_particles;
            append_particles<ParticleType::Domain>(ps, domain);
            if constexpr (layout_mode == LayoutMode::SoAChunked
                          or layout_mode == LayoutMode::SoAChunkedWinTS)
                domain.sort();
            patches.emplace_back(layout, std::move(ions));
        }
    }

    // a patch's moments zeroed and deposited
    void deposit_patch(std::size_t const i)
    {
        deposit_domain<dim, opts.interp_order>(patches[i].model.state.ions, patches[i].layout);
    }

    void deposit(std::string_view const how)
    {
        if (how == "serial")
            for (std::size_t i = 0; i < patches.size(); ++i)
                deposit_patch(i);
        else if (how == "pools")
            damn::core::ThreadPool::INSTANCE().patch_exec(
                patches.size(), [](std::size_t const i) { return i; },
                [&](std::size_t const i) { deposit_patch(i); });
        else if constexpr (deposits_on_graph<depositor_spec<Particles_t>()>)
        {
            auto accessor = test::make_model_level_accessor(patches, [&](int const i) {
                return std::forward_as_tuple(patches[i].model.state.ions,
                                             patches[i].model.state.electromag);
            });
            ParticlesDepositor<depositor_spec<Particles_t>(), decltype(accessor)> depositor{
                accessor};
            depositor.template operator()<ParticleType::Domain>().join();
        }
    }

    // every patch's density and flux values summed: the same whichever way deposited, up to
    //  the order of the sums
    std::array<double, 4> sums()
    {
        std::array<double, 4> sums{};
        for (auto& patch : patches)
        {
            auto& pop = *patch.model.state.ions.begin();
            for (double const v : pop.particleDensity())
                sums[0] += v;
            for (std::size_t c = 0; c < 3; ++c)
                for (double const v : pop.flux()[c])
                    sums[1 + c] += v;
        }
        return sums;
    }

    std::vector<mkn::kul::aggregate_adapter<Patch_t>> patches;
};

template<auto layout_mode>
int run(std::string_view const layout, std::string_view const how)
{
    if (how == "pools")
        damn::core::ThreadPool::INSTANCE().configure(threads, 1);
    else if (how == "graph"
             and deposits_on_graph<depositor_spec<typename Level<layout_mode>::Particles_t>()>)
        damn::core::init_graph(threads - 1);
    else if (how != "serial")
        return std::fprintf(stderr, "unknown way: %s\n", std::string{how}.c_str()), 1;

    Level<layout_mode> level_;
    level_.deposit(how); // warm up
    std::vector<double> ms(repeats);
    for (auto& t : ms)
    {
        auto const t0 = std::chrono::steady_clock::now();
        level_.deposit(how);
        t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
    }
    auto const sums = level_.sums();
    std::ranges::sort(ms);
    std::printf("%-15s %-7s %uD level %d, %zu patches of %d^%zu cells, ppc %zu (x%zu first) %zu "
                "threads: min "
                "%8.3f ms, median %8.3f ms, sums %.17g %.17g %.17g %.17g\n",
                std::string{layout}.c_str(), std::string{how}.c_str(), PLAMN_BENCH_DIM, level,
                level_.patches.size(), cells, Level<layout_mode>::dim, ppc, heavy,
                how == "serial" ? std::size_t{1} : threads, ms.front(), ms[ms.size() / 2], sums[0],
                sums[1], sums[2], sums[3]);
    return 0;
}

} // namespace plamn::core::bench

int main(int argc, char** argv)
{
    using namespace plamn::core;
    if (argc != 3)
        return std::fprintf(
                   stderr,
                   "usage: %s <AoSMapped|SoAChunked|SoAChunkedWinTS> <serial|pools|graph>\n",
                   argv[0]),
               1;
    std::string_view const layout = argv[1], how = argv[2];
    if (layout == "AoSMapped")
        return bench::run<LayoutMode::AoSMapped>(layout, how);
    if (layout == "SoAChunked")
        return bench::run<LayoutMode::SoAChunked>(layout, how);
    if (layout == "SoAChunkedWinTS")
        return bench::run<LayoutMode::SoAChunkedWinTS>(layout, how);
    return std::fprintf(stderr, "unknown layout: %s\n", argv[1]), 1;
}
