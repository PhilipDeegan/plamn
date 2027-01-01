// each step of a particles mover timed on its own, per layout (MoveSpec,
//  particles_synchronised_mover_def.hpp): the push in place, + its sync, + the deposit of the
//  pushed particles, all three, and the copy push with its deposit (UpdaterMode::domain_only). The
//  patches are copies of one patch for the load only: no patch ghost exchange between them.
//
//   mkn build -p bench_mover -dKO -g 0 -x res/mkn/mpi [-x res/mkn/clang_cuda] [-a
//   -DPLAMN_BENCH_DIM=2] mkn run -p bench_mover [-x ...]
//
// env: PLAMN_CELLS (20 a side), PLAMN_PPC (100), PLAMN_PATCHES (1), PLAMN_POOLS (1), PLAMN_THREADS
// (1, a pool's
//  threads), PLAMN_REPEATS (3: the fastest and the median printed), PLAMN_SEED, PLAMN_TIMESTEP,
//  PLAMN_WARM (1: each step once untimed first, on the same patches: without the first touches),
//  PLAMN_ONLY (the layouts whose name has it, e.g. GPU);
//  the device deposit PLAMN_GPU_TILE_DEPOSIT (shared_all, shared_one, global: core::tuning()'s
//  gpu_tile_deposit); tiles: damn's default tiling

#include "plamn/core/data/particles/appending/particles_appending.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover.hpp" // IWYU pragma: keep
#include "plamn/core/tuning.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "etc/bench/particles/bench_particles.hpp"
#include "tst/plamn/amr/resources_manager/test_resources_manager_fixtures.hpp"
#include "tst/plamn/core/data/electromag/test_electromag_fixtures.hpp"
#include "tst/plamn/core/data/grid/test_grid_fixtures.hpp"
#include "tst/plamn/core/data/ion_population/test_ion_population_fixtures.hpp"
#include "tst/plamn/core/data/particles/test_particles.hpp"

#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/exec/work_graph.hpp" // defaults to 1 thread, setup during static init!

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifndef PLAMN_BENCH_DIM
#define PLAMN_BENCH_DIM 3
#endif

namespace plamn::core::bench
{
auto static const cells     = mkn::kul::env::get_as("PLAMN_CELLS", std::uint32_t{20});
auto static const ppc       = mkn::kul::env::get_as("PLAMN_PPC", std::size_t{100});
auto static const n_patches = mkn::kul::env::get_as("PLAMN_PATCHES", std::size_t{1});
auto static const n_threads = mkn::kul::env::get_as("PLAMN_THREADS", std::size_t{1});
auto static const n_pools   = mkn::kul::env::get_as("PLAMN_POOLS", std::size_t{1});
auto static const repeats   = mkn::kul::env::get_as("PLAMN_REPEATS", std::size_t{3});
auto static const seed      = mkn::kul::env::get_as("PLAMN_SEED", std::size_t{1067});
auto static const dt        = mkn::kul::env::get_as("PLAMN_TIMESTEP", double{.001});
auto static const warm      = mkn::kul::env::get_as("PLAMN_WARM", std::size_t{0});
auto static const only      = mkn::kul::env::get_as("PLAMN_ONLY", std::string{});

bool static const premain = []() {
    DAMN_WITH_MKN_GPU({
        mkn::gpu::setLimitMallocHeapSize(std::uint64_t{500000000});
        // per-thread device stack (default ~1KB) overflows in the MultiBoris push kernel
        mkn::gpu::setLimitStackSize(std::size_t{16384});
    })
    plamn::core::tuning().gpu_tile_deposit
        = mkn::kul::env::get("PLAMN_GPU_TILE_DEPOSIT").value_or("");
    damn::core::ThreadPool::n_pools          = n_pools;
    damn::core::ThreadPool::threads_per_pool = n_threads;
    damn::core::init_graph(n_pools * n_threads - 1); // SoAChunkedWinTS: the level's tiles
    return true;
}();

// clang-format off
MoveSpec constexpr push         {.copy = false, .deposit = false, .sync = false};
MoveSpec constexpr push_sync    {.copy = false, .deposit = false, .sync = true};
MoveSpec constexpr push_deposit {.copy = false, .deposit = true,  .sync = false};
MoveSpec constexpr push_all     {.copy = false, .deposit = true,  .sync = true};
// clang-format on


template<std::size_t dim, auto layout_mode, auto alloc_mode, std::size_t interp = 1>
struct Case
{
    auto constexpr static ref_opts = SimOpts{.dimension = dim, .interp_order = interp};
    auto constexpr static opts     = SimOpts{.dimension    = dim,
                                             .interp_order = interp,
                                             .layout_mode  = layout_mode,
                                             .alloc_mode   = alloc_mode};

    using RefTypes                  = PLAMN_Types<ref_opts>::Hybrid;
    using Types                     = PLAMN_Types<opts>::Hybrid;
    using Layout_t                  = Types::Layout_t;
    using Ions_t                    = UsableIons_t<opts>;
    using EM_t                      = UsableElectromag<TensorFieldOptions<Types>{}>;
    using Patch_t                   = test::HybridPatch<Ions_t, EM_t>;
    using Patches                   = std::vector<mkn::kul::aggregate_adapter<Patch_t>>;
    using Particles_t               = Patch_t::Model_t::particles_type;
    bool constexpr static per_patch = layout_mode == LayoutMode::AoSMapped;

    typename RefTypes::Layout_t const ref_layout = *TestLayout<typename RefTypes::Layout_t>{cells};
    Layout_t const layout                        = *TestLayout<Layout_t>{cells};
    UsableIons_t<ref_opts> const ref_ions        = make_ions<ref_opts>(ref_layout, ppc, seed);

    Patches make_patches() const
    {
        Patches patches;
        for (std::size_t i = 0; i < n_patches; ++i)
            if constexpr (per_patch) // the reference layout: made as the reference, same seed
                patches.emplace_back(layout, make_ions<opts>(layout, ppc, seed));
            else
                patches.emplace_back(layout, from_ions<opts>(layout, ref_ions, ppc));
        if constexpr (is_chunked(layout_mode))
            for (auto& patch : patches) // the gaps a simulation's patch lays out (HybridPatch)
                for (auto& pop : patch.model.state.ions)
                {
                    auto& domain = pop.domainParticles();
                    domain.set_slack(over_alloc_fraction<layout_mode>(), layout.cells);
                    domain.sort();
                    if constexpr (is_tiled(layout_mode))
                    {
                        auto& ghosts = pop.levelGhostParticles();
                        ghosts.set_ghost_slack(over_alloc_fraction<layout_mode>(), layout.cells);
                        ghosts.sort();
                    }
                }
        return patches;
    }

    // false: a push in place needs its sync (def_movers.hpp unsort_unsynced)
    static constexpr bool cells_in_slots_()
    {
        if constexpr (requires { Particles_t::cells_in_slots; })
            return Particles_t::cells_in_slots;
        else
            return true;
    }

    template<MoveSpec spec, DepositSpec deposit = DepositSpec{}>
    void run(Patches& patches) const
    {
        using Boxing_t = MoverBoxing_t<Particles_t, Layout_t>;
        std::unordered_map<std::string, Boxing_t> boxings;
        boxings.try_emplace("patch_id", Boxing_t{layout, {layout.cells}});
        auto const quantities = [&](int i) {
            return std::forward_as_tuple(patches[i].model.state.ions,
                                         patches[i].model.state.electromag);
        };
        auto accessor = test::make_model_level_accessor(patches, quantities);
        ParticlesSynchronisedMover<mover_spec<Particles_t>(), decltype(accessor)>{accessor}
            .template update<spec, deposit>(boxings, dt);
        DAMN_WITH_MKN_GPU(mkn::gpu::sync();)
    }

    template<MoveSpec spec, DepositSpec deposit = DepositSpec{}>
    void time(std::string_view const name, std::string_view const step) const
    {
        if constexpr (per_patch and not spec.copy and not spec.sync)
            return; // AoSMapped: its in place push syncs as it goes
        else if constexpr (not spec.copy and not spec.sync and not cells_in_slots_())
            return; // chunked: its crossers are the only record of their new cells, see
                    //  unsort_unsynced
        else if constexpr (layout_mode == LayoutMode::AoSTS and spec.sync)
            return; // a test layout: its sync sorts by hand, slow by design
        else
        {
            std::vector<double> ms;
            for (std::size_t r = 0; r < repeats; ++r)
            {
                auto patches = make_patches(); // not timed
                if (warm) // once untimed on the same patches: first touches (managed memory)
                    run<spec, deposit>(patches);
                auto const t0 = std::chrono::steady_clock::now();
                run<spec, deposit>(patches);
                auto const t1 = std::chrono::steady_clock::now();
                ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(ms.begin(), ms.end());
            auto const particles = static_cast<double>(n_patches * layout.cells.size() * ppc);
            std::printf("%-22s %-14s %10.3f %10.3f %8.2f\n", std::string{name}.c_str(),
                        std::string{step}.c_str(), ms[0], ms[ms.size() / 2],
                        ms[0] * 1e6 / particles);
        }
    }

    void operator()(std::string_view const name) const
    {
        if constexpr (tiles_fields(layout_mode))
        { // what the deposit stages per tile: its field's largest tile, ghosts included
            auto patches     = make_patches();
            auto const& rho  = patches[0].model.state.ions[0].particleDensity();
            auto const nodes = rho.max_tile_size();
            std::printf("%-22s tiles %zu, largest density tile %u nodes (%.1f a side), %zu "
                        "particles a tile\n",
                        std::string{name}.c_str(), static_cast<std::size_t>(tile_count(rho)),
                        static_cast<unsigned>(nodes), std::cbrt(static_cast<double>(nodes)),
                        layout.cells.size() * ppc / static_cast<std::size_t>(tile_count(rho)));
        }
        time<push>(name, "push");
        time<push_sync>(name, "push+sync");
        time<push_deposit>(name, "push+deposit");
        time<push_all>(name, "push+sync+dep");
        time<copy_spec>(name, "copy+deposit");
        if constexpr (alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
        { // the device deposit after an in place push, 8 warps a tile (DepositSpec)
            time<push_deposit, DepositSpec{.warps = 8}>(name, "push+dep w8");
            time<push_all, DepositSpec{.warps = 8}>(name, "push+sync+dep w8");
        }
    }
};

template<std::size_t dim, auto layout_mode, auto alloc_mode, std::size_t interp = 1>
void run_case(std::string_view const name)
{
    if (!only.empty() and name.find(only) == std::string_view::npos)
        return;
    Case<dim, layout_mode, alloc_mode, interp>{}(name);
}

} // namespace plamn::core::bench


int main()
{
    using namespace plamn::core;
    using namespace plamn::core::bench;
    using enum LayoutMode;
    using enum damn::AllocatorMode;
    auto constexpr dim = std::size_t{PLAMN_BENCH_DIM};

    std::printf("%uD, %u^%u cells, %zu ppc, %zu patch(es), %zu thread(s), %zu repeat(s)\n",
                static_cast<unsigned>(dim), cells, static_cast<unsigned>(dim), ppc, n_patches,
                n_threads, repeats);
    std::printf("%-22s %-14s %10s %10s %8s\n", "layout", "step", "min ms", "median ms", "ns/part");

    run_case<dim, AoSMapped, CPU>("AoSMapped");
    run_case<dim, AoS, CPU>("AoS");
    run_case<dim, AoSTS, CPU>("AoSTS");
    run_case<dim, AoSCMTS, CPU>("AoSCMTS");
    run_case<dim, AoSPCTS, CPU>("AoSPCTS");
    DAMN_WITH_THRUST(run_case<dim, SoAChunked, CPU>("SoAChunked");)
    DAMN_WITH_THRUST(run_case<dim, SoAChunkedWinTS, CPU>("SoAChunkedWinTS");)
    // untiled: a kernel per array, global atomics (the reference for the tile deposits below)
    DAMN_WITH_GPU(
        DAMN_WITH_THRUST(run_case<dim, SoAChunked, GPU_UNIFIED>("SoAChunked GPU_UNIFIED");))
    DAMN_WITH_GPU(run_case<dim, AoSTS, GPU_UNIFIED>("AoSTS GPU_UNIFIED");)
    DAMN_WITH_GPU(run_case<dim, AoSTS, GPU_UNIFIED, 2>("AoSTS GPU_UNIFIED i2");)
    return 0;
}
