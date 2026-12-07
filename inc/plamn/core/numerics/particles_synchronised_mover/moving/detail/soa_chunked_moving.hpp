#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_MOVING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_MOVING_HPP

// MultiBorisBackend<SoAChunked>: batched in phases on the host:
//  doc/core/numerics/particles_synchronised_mover/moving/particles_moving.md

#include "plamn/core/data/grid/ghost_width_calculator.hpp"
#include "plamn/core/data/particles/mutators/chunked/on_device.hpp"
#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/interpolator/cell_gather.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/def_moving.hpp"

#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"

#include "mkn/kul/throw.hpp"

namespace plamn::core::boris
{
struct MoveTwoCellException;
} // namespace plamn::core::boris

#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/soa_chunked_moving_avx.hpp"
#include "plamn/core/utilities/lanes.hpp"

#include <array>
#include <cmath>
#include <cstdlib>

namespace plamn::core
{
template<LayoutMode layout, typename ModelAccessor, typename Interpolator>
struct MultiBorisBackend;

template<typename ModelAccessor, typename Interpolator>
struct MultiBorisBackend<LayoutMode::SoAChunked, ModelAccessor, Interpolator>
    : public MultiBorisBackend<LayoutMode::AoS, ModelAccessor, Interpolator>
{
    using Super               = MultiBorisBackend<LayoutMode::AoS, ModelAccessor, Interpolator>;
    using MultiBoris_t        = Super::MultiBoris_t;
    using Particles_t         = Super::Particles_t;
    using Interpolator_t      = Super::Interpolator_t;
    static constexpr auto dim = Super::dim;
    static constexpr bool cpu = Super::alloc_mode == damn::AllocatorMode::CPU;
    using Particle_t          = Particle<dim>;

    template<MultiBorisMode mode>
    static void move_pooled(MultiBoris_t& in, auto const& boxings)
    {
        if constexpr (cpu)
            damn::core::ThreadPool::INSTANCE().patch_exec(
                in.accessor.size(), [&](auto const i) { return in.accessor[i]; },
                [&](auto& view) { move_patch<mode>(in, view, boxings); });
        else
            Super::template move_pooled<mode>(in, boxings);
    }

    template<MultiBorisMode mode>
    static void move_cpu_copy(auto& in, auto const& boxings, auto const i)
    {
        if constexpr (cpu)
        {
            auto view = in.accessor[i];
            move_patch<mode>(in, view, boxings);
        }
        else
            Super::template move_cpu_copy<mode>(in, boxings, i);
    }

    template<MultiBorisMode mode>
    static void move_rest(auto& in, auto const& boxings, auto const i)
    {
        if constexpr (cpu)
        {
            auto view = in.accessor[i];
            move_patch<mode>(in, view, boxings);
        }
        else
            move_rest_on_device_(in, boxings, i);
    }

    // COPY on the device: each chunk's particles pushed as copies, deposited (atomics) if they
    //  stay in the patch's non level ghost boxes
    template<MultiBorisMode mode>
    static void move_gpu_copy([[maybe_unused]] auto& in, [[maybe_unused]] auto const i)
    {
#if DAMN_HAVE_MKN_GPU
        using Layout_t    = Super::Layout_t;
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
            push_chunks_<ParticleType::Domain, /*ref=*/false>(in.streamer.streams[i],
                                                              pop.domainParticles(), emv, layout,
                                                              ghostBox, halfdt, coef1, deposit);
            push_chunks_<ParticleType::LevelGhost, /*ref=*/false>(
                in.streamer.streams[i], pop.levelGhostParticles(), emv, layout, ghostBox, halfdt,
                coef1, deposit);
        }
#endif
    }

    // REF on the device: each slot's key (chunked::stayed, its new cell's, chunked::left_shell)
    //  for the sync
    static void move_rest_on_device_([[maybe_unused]] auto& in,
                                     [[maybe_unused]] auto const& boxings,
                                     [[maybe_unused]] auto const i)
    {
#if DAMN_HAVE_MKN_GPU
        auto view           = in.accessor[i];
        auto [ions, em]     = view.args;
        auto const emv      = untiled_view(em);
        auto const layout   = view.layout;
        auto const ghostBox = boxings.at(view.patchID()).ghostBox;
        auto const halfdt   = in.mesh(layout.dx, in.dt);
        auto const none     = [] DAMN_ALL(auto const&) {};
        for (auto& pop : ions)
        {
            double const coef1 = pop.charge() * (0.5 * in.dt / pop.mass());
            push_chunks_<ParticleType::Domain, /*ref=*/true>(in.streamer.streams[i],
                                                             pop.domainParticles(), emv, layout,
                                                             ghostBox, halfdt, coef1, none);
            push_chunks_<ParticleType::LevelGhost, /*ref=*/true>(
                in.streamer.streams[i], pop.levelGhostParticles(), emv, layout, ghostBox, halfdt,
                coef1, none);
        }
#endif
    }

    // one array's chunks as the push kernel reads them (device copyable): its first block in the
    //  launch, 32 chunks a block
    struct PushChunks
    {
        chunked::DeviceColumns<dim> cols;
        chunk_offset_t const* starts;
        chunk_offset_t const* sizes;
        chunk_offset_t* keys;  // REF: per slot
        chunk_offset_t* dirty; // REF: per block, its chunks with a particle that changed cell
        damn::core::Box<int, dim> shell;
        std::size_t cells, first_block;
    };

    // particles ready for a push on the device (sorted; REF: its keys and dirty words sized, the
    //  push's record the keys), as PushChunks, its blocks from first_block
    template<bool ref>
    static PushChunks push_chunks_of_(auto& particles, std::size_t const first_block)
    {
        if (!particles.sorted()) // appended to since: a slot's cell is its chunk's
            particles.sort();
        auto const shell        = particles.shell();
        std::size_t const cells = shell.size();
        PushChunks a{chunked::DeviceColumns<dim>::of(particles),
                     particles.starts_.data(),
                     particles.sizes_.data(),
                     nullptr,
                     nullptr,
                     shell,
                     cells,
                     first_block};
        if constexpr (ref)
        {
            particles.slots_.resize(particles.slots(), /*copy=*/false);
            particles.dirty_.resize((cells + 31) / 32, /*copy=*/false);
            a.keys  = particles.slots_.data();
            a.dirty = particles.dirty_.data();
            particles.crossers_.clear();
            particles.crossers_valid_ = true;  // the device's record: the keys
            particles.size_valid_     = false; // the leavers counted by the sync
        }
        return a;
    }

    // the push of one chunk, the lanes of a warp striding it: REF stores the motion and each
    //  slot's key, COPY deposits(p); whether a particle changed cell
    template<auto type, bool ref>
    static bool push_chunk_(PushChunks const& a, std::size_t const c, std::size_t const lane,
                            auto const& emv, auto const& layout, auto const& ghostBox,
                            auto const& halfdt, double const coef1, auto const& deposit) DAMN_ALL
    {
        auto const cell = Chunks<dim>::cell(a.shell, c);
        bool any        = false;
        for (std::size_t j = a.starts[c] + lane; j < a.starts[c] + a.sizes[c]; j += 32)
        {
            auto p = a.cols.particle(j, cell);
            bool const accel
                = Super::template push_particle<type>(p, emv, layout, ghostBox, halfdt, coef1);
            if constexpr (ref)
            {
                a.cols.store_motion(j, p);
                a.keys[j] = chunked::key_of<dim>(a.shell, cell, p.iCell());
                any       = any or a.keys[j] != chunked::stayed;
            }
            else if (accel)
                deposit(p);
        }
        return any;
    }

    // a warp per chunk, a block per 32 chunks of an array, arrays(block) the block's array and
    //  its block within it. REF: a word of dirty bits per block (set from the block's flags, no
    //  atomics)
    template<auto type, bool ref>
    static void
    push_blocks_([[maybe_unused]] auto& stream, [[maybe_unused]] std::size_t blocks,
                 [[maybe_unused]] auto const& arrays, [[maybe_unused]] auto const& emv,
                 [[maybe_unused]] auto const& layout, [[maybe_unused]] auto const& ghostBox,
                 [[maybe_unused]] auto const& halfdt, [[maybe_unused]] double const coef1,
                 [[maybe_unused]] auto const& deposit)
    {
#if DAMN_HAVE_MKN_GPU
        if (blocks == 0)
            return;
        auto const push
            = [=] DAMN_ALL(PushChunks const& a, std::size_t const c, std::size_t const lane) {
                  return push_chunk_<type, ref>(a, c, lane, emv, layout, ghostBox, halfdt, coef1,
                                                deposit);
              };
#if DAMN_HAVE_MKN_GPU_HW
        using Launcher = damn::core::gpu::BlockPerLauncher</*sync=*/false>;
        // 8 warps a block (the push's registers: 1024 threads do not fit), each 4 of its chunks
        std::uint32_t constexpr static threads = 256, warps = threads / 32;
        Launcher{blocks, threads}.stream(stream, [=] DAMN_ALL() {
            __shared__ chunk_offset_t moved[32]; // a chunk had a particle change cell
            auto const t       = Launcher::thread_idx();
            auto const& [a, b] = arrays(static_cast<std::size_t>(Launcher::block_idx()));
            for (std::uint32_t k = t; k < 32; k += threads)
                moved[k] = 0;
            __syncthreads();
            for (std::uint32_t k = t / 32; k < 32; k += warps)
                if (auto const c = b * 32 + k; c < a.cells and push(a, c, t % 32))
                    moved[k] = 1; // the warp's lanes all store the same
            if constexpr (ref)
            {
                __syncthreads();
                if (t == 0)
                {
                    chunk_offset_t word = 0;
                    for (std::uint32_t k = 0; k < 32; ++k)
                        word |= moved[k] ? (chunk_offset_t{1} << k) : 0;
                    a.dirty[b] = word;
                }
            }
        });
#else // mkn.gpu's CPU backend: the same per chunk, on the host
        stream.sync();
        for (std::size_t block = 0; block < blocks; ++block)
        {
            auto const& [a, b]  = arrays(block);
            chunk_offset_t word = 0;
            for (std::size_t w = 0; w < 32 and b * 32 + w < a.cells; ++w)
            {
                bool any = false;
                for (std::size_t lane = 0; lane < 32; ++lane)
                    any = push(a, b * 32 + w, lane) or any;
                word |= any ? (chunk_offset_t{1} << w) : 0;
            }
            if constexpr (ref)
                a.dirty[b] = word;
        }
#endif
#endif
    }

    // one array's push on the device: a launch
    template<auto type, bool ref>
    static void
    push_chunks_([[maybe_unused]] auto& stream, auto& particles, [[maybe_unused]] auto const& emv,
                 [[maybe_unused]] auto const& layout, [[maybe_unused]] auto const& ghostBox,
                 [[maybe_unused]] auto const& halfdt, [[maybe_unused]] double const coef1,
                 [[maybe_unused]] auto const& deposit)
    {
#if DAMN_HAVE_MKN_GPU
        if (particles.size() == 0)
            return;
        auto const a = push_chunks_of_<ref>(particles, 0);
        struct One
        {
            PushChunks a;
            std::pair<PushChunks const&, std::size_t> operator()(std::size_t const b) const DAMN_ALL
            {
                return {a, b};
            }
        };
        push_blocks_<type, ref>(stream, (a.cells + 31) / 32, One{a}, emv, layout, ghostBox, halfdt,
                                coef1, deposit);
#endif
    }

    // push_arrays_'s tables in unified memory, read by its launch: the caller's, untouched until
    //  the launch is done (kept between pushes: no allocation once grown)
    struct PushTables
    {
#if DAMN_HAVE_MKN_GPU
        damn::core::gpu::Vec_t<PushChunks> table;
        damn::core::gpu::Vec_t<std::uint32_t> array_of; // per block, its array in table
#endif
    };

    // the push of many arrays on the device (a tile set's: tiles of SoAChunked arrays) in one
    //  launch: each array's blocks after the ones before it, a block's array from tables
    template<auto type, bool ref>
    static void
    push_arrays_([[maybe_unused]] auto& stream, [[maybe_unused]] PushTables& tables,
                 [[maybe_unused]] auto&& arrays_of, [[maybe_unused]] std::size_t const n_arrays,
                 [[maybe_unused]] auto const& emv, [[maybe_unused]] auto const& layout,
                 [[maybe_unused]] auto const& ghostBox, [[maybe_unused]] auto const& halfdt,
                 [[maybe_unused]] double const coef1, [[maybe_unused]] auto const& deposit)
    {
#if DAMN_HAVE_MKN_GPU
        auto& [table, array_of] = tables;
        table.clear(), array_of.clear();
        std::size_t blocks = 0;
        for (std::size_t i = 0; i < n_arrays; ++i)
            if (auto& particles = arrays_of(i); particles.size() > 0)
            {
                table.push_back(push_chunks_of_<ref>(particles, blocks));
                auto const n = (table.back().cells + 31) / 32;
                array_of.insert(array_of.end(), n, static_cast<std::uint32_t>(table.size() - 1));
                blocks += n;
            }
        struct Many
        {
            PushChunks const* table;
            std::uint32_t const* array_of;
            std::pair<PushChunks const&, std::size_t> operator()(std::size_t const b) const DAMN_ALL
            {
                auto const& a = table[array_of[b]];
                return {a, b - a.first_block};
            }
        };
        push_blocks_<type, ref>(stream, blocks, Many{table.data(), array_of.data()}, emv, layout,
                                ghostBox, halfdt, coef1, deposit);
#endif
    }

    template<MultiBorisMode mode>
    static void move_patch(auto& in, auto& view, auto const& boxings)
    {
        DAMN_LOG_SCOPE(3, "MultiBoris::chunked::move_patch");
        static_assert(cpu, "GPU_UNIFIED: the device kernels (move_rest, move_gpu_copy)");

        auto [ions, em]    = view.args;
        auto const& layout = view.layout;
        auto const& boxing = boxings.at(view.patchID());
        auto const halfdt  = in.mesh(layout.dx, in.dt);

        for (auto& pop : ions)
        {
            double const coef1 = pop.charge() * (0.5 * in.dt / pop.mass());
            batched<ParticleType::Domain, mode>(pop.domainParticles(), pop, em, layout, boxing,
                                                halfdt, coef1);
            batched<ParticleType::LevelGhost, mode>(pop.levelGhostParticles(), pop, em, layout,
                                                    boxing, halfdt, coef1);
        }
    }

    // the push on lanes of the columns, blocks of Lanes (the build's: utilities/lanes.hpp):
    //  doc/core/numerics/particles_synchronised_mover/moving/particles_moving.md
    //  REF: a level ghost leaving the ghost box on the first half step is stored half pushed, not
    //  accelerated (post_move_sync drops it). Gap slots (weight 0) are computed with the others
    //  and neither stored nor deposited
    template<auto type, MultiBorisMode mode, typename Lanes = lanes::Build>
    static void batched(auto& particles, auto& pop, auto const& em, auto const& layout,
                        auto const& boxing, auto const& halfdt, double const coef1)
    {
        static constexpr std::size_t L = Lanes::L;
        static constexpr bool copy     = mode == MultiBorisMode::COPY;
        // the REF push records its crossings (the slots hold no cell): the sync resettles them, a
        //  sort places them
        static constexpr bool record = !copy;
        if (!particles.sorted()) // appended to since (pending): a slot's cell is its chunk's
            particles.sort();
        if constexpr (record)
            particles.begin_crossers();

        auto& rhoP = pop.particleDensity();
        auto& flux = pop.flux();

        using Window       = boris::block::Window<dim, Lanes>;
        auto const dep_box = damn::core::grow(
            layout.cells, std::decay_t<decltype(layout)>::options.field_ghost_width);
        auto const reset = [&](Window& win, auto const& cell) {
            win.reset(cell, dep_box);
            win.deposits = isIn(cell, boxing.nonLevelGhostBox);
        };
        auto const flush = [&](Window const& win) { win.flush(rhoP, flux); };

        auto const push = boris::block::push<type, mode, Interpolator_t, Lanes, record>(
            em, layout, boxing, halfdt, coef1, rhoP, flux);
        auto const crossed = [&](std::size_t const i, auto const& from, auto const& to) {
            particles.add_crosser(i, from, to);
        };
        auto const block = [&](std::size_t const i0, std::size_t const n, auto const* g,
                               auto const& cell, Window* win) {
            push(boris::block::columns(particles), i0, n, g, cell, win, crossed);
        };

        using Gather_t                 = CellGatherV<dim, Lanes>;
        static constexpr bool per_cell = Interpolator_t::interp_order == 1;
        Gather_t const* const none     = nullptr;

        if constexpr (per_cell)
        {
            Gather_t g;
            Window win;
            damn::core::for_each_point(particles.shell(), [&](auto const& cell) {
                auto const [b, size] = particles.cell_range(cell);
                if (size == 0)
                    return;
                std::array<int, dim> amr;
                for (std::size_t k = 0; k < dim; ++k)
                    amr[k] = cell[k];
                if (!isIn(cell, boxing.ghostBox)) // the stencils would leave the fields:
                {                                 //  per lane (not accelerated anyway)
                    for (std::size_t i = b; i < b + size; i += L)
                        block(i, std::min(L, b + size - i), none, amr, nullptr);
                    return;
                }
                g.load(em, layout, cell);
                if constexpr (copy)
                    reset(win, cell);
                for (std::size_t i = b; i < b + size; i += L)
                    block(i, std::min(L, b + size - i), &g, amr, copy ? &win : nullptr);
                if constexpr (copy)
                    flush(win);
            });
            return;
        }

        particles.for_each_cell([&](auto const& cell, std::size_t const b, std::size_t const size) {
            for (std::size_t i = b; i < b + size; i += L)
                block(i, std::min(L, b + size - i), none, cell, nullptr);
        });
    }
};

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_MOVING_HPP
