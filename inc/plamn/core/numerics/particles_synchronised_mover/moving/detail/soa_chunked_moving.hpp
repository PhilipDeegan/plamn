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

#if defined(MKN_WITH_MKN_AVX) // the block push on avx lanes
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/soa_chunked_moving_avx.hpp"
#endif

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
        using Layout_t  = Super::Layout_t;
        using Deposit_t = core::Interpolator<dim, Layout_t::options.interp_order, /*atomic=*/true>;
        auto view       = in.accessor[i];
        auto [ions, em] = view.args;
        auto const emv  = untiled_view(em);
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

    // a warp per chunk, a block per 32 chunks: a slot's cell is its chunk's. REF: the
    //  motion stored, each slot's key in slots_, a word of dirty bits per block (its chunks with
    //  a particle that changed cell: set from the block's flags, no atomics); COPY: deposit(p)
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
        if (!particles.sorted()) // appended to since: a slot's cell is its chunk's
            particles.sort();
        auto const shell         = particles.shell();
        std::size_t const cells  = shell.size();
        std::size_t const blocks = (cells + 31) / 32;
        auto const cols          = chunked::DeviceColumns<dim>::of(particles);
        auto const* starts       = particles.starts_.data();
        auto const* sizes        = particles.sizes_.data();
        chunk_offset_t* keys     = nullptr;
        chunk_offset_t* dirty    = nullptr;
        if constexpr (ref)
        {
            particles.slots_.resize(particles.slots(), /*copy=*/false);
            particles.dirty_.resize(blocks, /*copy=*/false);
            keys  = particles.slots_.data();
            dirty = particles.dirty_.data();
            particles.crossers_.clear();
            particles.crossers_valid_ = true;  // the device's record: the keys
            particles.size_valid_     = false; // the leavers counted by the sync
        }
        auto const push = [=] DAMN_ALL(std::size_t const c, std::size_t const lane) {
            auto const cell = Chunks<dim>::cell(shell, c);
            bool any        = false;
            for (std::size_t j = starts[c] + lane; j < starts[c] + sizes[c]; j += 32)
            {
                auto p = cols.particle(j, cell);
                bool const accel
                    = Super::template push_particle<type>(p, emv, layout, ghostBox, halfdt, coef1);
                if constexpr (ref)
                {
                    cols.store_motion(j, p);
                    keys[j] = chunked::key_of<dim>(shell, cell, p.iCell());
                    any     = any or keys[j] != chunked::stayed;
                }
                else if (accel)
                    deposit(p);
            }
            return any;
        };
#if DAMN_HAVE_MKN_GPU_HW
        using Launcher = damn::core::gpu::BlockPerLauncher</*sync=*/false>;
        // 8 warps a block (the push's registers: 1024 threads do not fit), each 4 of its chunks
        std::uint32_t constexpr static threads = 256, warps = threads / 32;
        Launcher{blocks, threads}.stream(stream, [=] DAMN_ALL() {
            __shared__ chunk_offset_t moved[32]; // a chunk had a particle change cell
            auto const t = Launcher::thread_idx();
            for (std::uint32_t k = t; k < 32; k += threads)
                moved[k] = 0;
            __syncthreads();
            for (std::uint32_t k = t / 32; k < 32; k += warps)
                if (auto const c = static_cast<std::size_t>(Launcher::block_idx()) * 32 + k;
                    c < cells and push(c, t % 32))
                    moved[k] = 1; // the warp's lanes all store the same
            if constexpr (ref)
            {
                __syncthreads();
                if (t == 0)
                {
                    chunk_offset_t word = 0;
                    for (std::uint32_t k = 0; k < 32; ++k)
                        word |= moved[k] ? (chunk_offset_t{1} << k) : 0;
                    dirty[Launcher::block_idx()] = word;
                }
            }
        });
#else // mkn.gpu's CPU backend: the same per chunk, on the host
        stream.sync();
        for (std::size_t b = 0; b < blocks; ++b)
        {
            chunk_offset_t word = 0;
            for (std::size_t w = 0; w < 32 and b * 32 + w < cells; ++w)
            {
                bool any = false;
                for (std::size_t lane = 0; lane < 32; ++lane)
                    any = push(b * 32 + w, lane) or any;
                word |= any ? (chunk_offset_t{1} << w) : 0;
            }
            if constexpr (ref)
                dirty[b] = word;
        }
#endif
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
#if defined(MKN_WITH_MKN_AVX)
            batched_avx<ParticleType::Domain, mode>(pop.domainParticles(), pop, em, layout, boxing,
                                                    halfdt, coef1);
            batched_avx<ParticleType::LevelGhost, mode>(pop.levelGhostParticles(), pop, em, layout,
                                                        boxing, halfdt, coef1);
            continue;
#endif
            batched<ParticleType::Domain, mode>(pop.domainParticles(), pop, em, layout, boxing,
                                                halfdt, coef1);
            batched<ParticleType::LevelGhost, mode>(pop.levelGhostParticles(), pop, em, layout,
                                                    boxing, halfdt, coef1);
        }
    }

    // the push on lanes of the columns:
    // doc/core/numerics/particles_synchronised_mover/moving/particles_moving.md
    //  REF: a level ghost leaving the ghost box on the first half step is stored half pushed, not
    //  accelerated (post_move_sync drops it). Gap slots (weight 0) are computed with the others
    //  and neither stored nor deposited
    static constexpr std::size_t lanes = 8;

    template<auto type, MultiBorisMode mode>
    static void batched(auto& particles, auto& pop, auto const& em, auto const& layout,
                        auto const& boxing, auto const& halfdt, double const coef1)
    {
        static constexpr bool copy  = mode == MultiBorisMode::COPY;
        static constexpr auto limit = static_cast<double>(particle_half_push_limit);

        Interpolator_t interp;
        auto& rhoP = pop.particleDensity();
        auto& flux = pop.flux();

        if (!particles.sorted()) // appended to since (pending): a slot's cell is its chunk's
            particles.sort();
        // the REF push records the particles that changed cell (the slots hold no cell): the sync
        //  resettles them, a sort places them
        if constexpr (!copy)
            particles.begin_crossers();

        auto& W = particles.weight();
        auto& D = particles.delta();
        auto& V = particles.v();

        // E, B zeroed: the lanes not interpolated are read (and masked) all the same
        double w[lanes], d[dim][lanes], v[3][lanes], E[3][lanes]{}, B[3][lanes]{};
        int c[dim][lanes];
        bool live[lanes], accel[lanes];

        // delta += halfdt v, the cell crossed into c (boris::advance on the lanes); a lane of
        //  mask moving more than the limit throws boris::advance's exception
        auto const advance = [&](bool const* mask) {
            bool over    = false;
            double bad_x = 0, bad_v = 0; // a lane over the limit, for the exception
            for (std::size_t k = 0; k < dim; ++k)
                for (std::size_t l = 0; l < lanes; ++l)
                {
                    double const x = d[k][l] + halfdt[k] * v[k][l];
                    bool const b   = mask[l] and std::abs(x) > limit;
                    over           = over or b;
                    bad_x          = b ? x : bad_x;
                    bad_v          = b ? v[k][l] : bad_v;
                    double const f = std::floor(x);
                    d[k][l]        = x - f;
                    // over the limit (thrown below, or a lane not stepped): no int conversion
                    c[k][l] = std::abs(x) > limit ? c[k][l] : static_cast<int>(f + c[k][l]);
                }
            if (over) [[unlikely]]
                mkn::kul::throw_exception<boris::MoveTwoCellException>(bad_x, bad_v);
        };
        auto const lane_particle = [&](std::size_t const l) {
            Particle_t p;
            p.weight() = w[l];
            for (std::size_t k = 0; k < dim; ++k)
            {
                p.iCell()[k] = c[k][l];
                p.delta()[k] = d[k][l];
            }
            for (std::size_t k = 0; k < 3; ++k)
                p.v()[k] = v[k][l];
            return p;
        };

        // cell: the chunk's cell (AMR), its stencils in g for the per cell gather, or g null
        auto const block
            = [&](std::size_t const i0, std::size_t const n, auto const* g, auto const& cell) {
                  // always `lanes` lanes (fixed trip counts, the loops vectorise alike): a partial
                  //  block's extra lanes copy its last slot, not live
                  std::size_t slot[lanes];
                  for (std::size_t l = 0; l < lanes; ++l)
                      slot[l] = i0 + (l < n ? l : n - 1);
                  for (std::size_t l = 0; l < lanes; ++l)
                      w[l] = W[slot[l]];
                  for (std::size_t k = 0; k < dim; ++k)
                      for (std::size_t l = 0; l < lanes; ++l)
                      {
                          c[k][l] = cell[k];
                          d[k][l] = D[k][slot[l]];
                      }
                  for (std::size_t k = 0; k < 3; ++k)
                      for (std::size_t l = 0; l < lanes; ++l)
                          v[k][l] = V[k][slot[l]];
                  for (std::size_t l = 0; l < lanes; ++l)
                      live[l] = l < n and w[l] != 0;

                  advance(live);

                  for (std::size_t l = 0; l < lanes; ++l)
                  {
                      accel[l] = live[l];
                      if constexpr (type == ParticleType::LevelGhost)
                          accel[l] = accel[l] and isIn(lane_particle(l).iCell(), boxing.ghostBox);
                  }

                  // m2p: from the cell's stencils on the lanes still in the cell at mid step,
                  //  else per lane (the stencils differ)
                  bool in_cell[lanes];
                  for (std::size_t l = 0; l < lanes; ++l)
                  {
                      in_cell[l] = g != nullptr;
                      if (in_cell[l])
                          for (std::size_t k = 0; k < dim; ++k)
                              in_cell[l] = in_cell[l] and c[k][l] == cell[k];
                  }
                  if (g)
                      g->gather(d, E, B);
                  for (std::size_t l = 0; l < lanes; ++l)
                  {
                      if (!accel[l] or in_cell[l])
                          continue;
                      auto const [pE, pB] = interp.m2p(lane_particle(l), em, layout);
                      for (std::size_t k = 0; k < 3; ++k)
                      {
                          E[k][l] = pE[k];
                          B[k][l] = pB[k];
                      }
                  }

                  // boris::accelerate on the lanes
                  double v1[3][lanes];
                  for (std::size_t l = 0; l < lanes; ++l)
                  {
                      double const vx1 = v[0][l] + coef1 * E[0][l];
                      double const vy1 = v[1][l] + coef1 * E[1][l];
                      double const vz1 = v[2][l] + coef1 * E[2][l];
                      double const rx = coef1 * B[0][l], ry = coef1 * B[1][l], rz = coef1 * B[2][l];
                      double const rx2 = rx * rx, ry2 = ry * ry, rz2 = rz * rz;
                      double const rxry = rx * ry, rxrz = rx * rz, ryrz = ry * rz;
                      double const invDet = 1. / (1. + rx2 + ry2 + rz2);
                      double const mxx = 1. + rx2 - ry2 - rz2, mxy = 2. * (rxry + rz),
                                   mxz = 2. * (rxrz - ry);
                      double const myx = 2. * (rxry - rz), myy = 1. + ry2 - rx2 - rz2,
                                   myz = 2. * (ryrz + rx);
                      double const mzx = 2. * (rxrz + ry), mzy = 2. * (ryrz - rx),
                                   mzz = 1. + rz2 - rx2 - ry2;
                      v1[0][l] = (mxx * vx1 + mxy * vy1 + mxz * vz1) * invDet + coef1 * E[0][l];
                      v1[1][l] = (myx * vx1 + myy * vy1 + myz * vz1) * invDet + coef1 * E[1][l];
                      v1[2][l] = (mzx * vx1 + mzy * vy1 + mzz * vz1) * invDet + coef1 * E[2][l];
                  }
                  for (std::size_t k = 0; k < 3; ++k)
                      for (std::size_t l = 0; l < lanes; ++l)
                          v[k][l] = accel[l] ? v1[k][l] : v[k][l];

                  // second half step, the lanes not accelerated stay where the first left them
                  int c1[dim][lanes];
                  double d1[dim][lanes];
                  for (std::size_t k = 0; k < dim; ++k)
                      for (std::size_t l = 0; l < lanes; ++l)
                      {
                          c1[k][l] = c[k][l];
                          d1[k][l] = d[k][l];
                      }
                  advance(accel);
                  for (std::size_t k = 0; k < dim; ++k)
                      for (std::size_t l = 0; l < lanes; ++l)
                      {
                          c[k][l] = accel[l] ? c[k][l] : c1[k][l];
                          d[k][l] = accel[l] ? d[k][l] : d1[k][l];
                      }

                  if constexpr (copy)
                  {
                      for (std::size_t l = 0; l < lanes; ++l)
                          if (accel[l])
                          {
                              auto const p = lane_particle(l);
                              if (isIn(p.iCell(), boxing.nonLevelGhostBox))
                                  interp.particleToMesh(p, rhoP, flux, layout);
                          }
                  }
                  else
                  {
                      for (std::size_t l = 0; l < n; ++l)
                      {
                          if (!live[l])
                              continue;
                          std::array<int, dim> to;
                          bool moved = false;
                          for (std::size_t k = 0; k < dim; ++k)
                          {
                              to[k] = c[k][l];
                              moved = moved or to[k] != cell[k];
                          }
                          if (moved)
                              particles.add_crosser(i0 + l, cell, to);
                      }
                      for (std::size_t k = 0; k < dim; ++k)
                          for (std::size_t l = 0; l < n; ++l)
                              if (live[l])
                                  D[k][i0 + l] = d[k][l];
                      for (std::size_t k = 0; k < 3; ++k)
                          for (std::size_t l = 0; l < n; ++l)
                              if (live[l])
                                  V[k][i0 + l] = v[k][l];
                  }
              };

        using Gather_t = CellGather1<dim, lanes>;
        static constexpr bool per_cell
            = type == ParticleType::Domain and Interpolator_t::interp_order == 1;
        Gather_t const* const none = nullptr;

        if constexpr (per_cell)
        {
            Gather_t g;
            damn::core::for_each_point(particles.shell(), [&](auto const& cell) {
                auto const [b, size] = particles.cell_range(cell);
                if (size == 0)
                    return;
                g.load(em, layout, cell);
                std::array<int, dim> amr;
                for (std::size_t k = 0; k < dim; ++k)
                    amr[k] = cell[k];
                std::size_t i = b;
                for (; i + lanes <= b + size; i += lanes)
                    block(i, lanes, &g, amr);
                if (i < b + size)
                    block(i, b + size - i, &g, amr);
            });
            return;
        }

        particles.for_each_cell([&](auto const& cell, std::size_t const b, std::size_t const size) {
            std::size_t i = b;
            for (; i + lanes <= b + size; i += lanes)
                block(i, lanes, none, cell);
            if (i < b + size)
                block(i, b + size - i, none, cell);
        });
    }

#if defined(MKN_WITH_MKN_AVX)
    // batched on the widest mkn::avx double lanes the build has (-w mkn.avx):
    //  doc/core/numerics/particles_synchronised_mover/moving/particles_moving.md
    static constexpr std::size_t avx_lanes = mkn::avx::Options::N<double>();

    template<auto type, MultiBorisMode mode>
    static void batched_avx(auto& particles, auto& pop, auto const& em, auto const& layout,
                            auto const& boxing, auto const& halfdt, double const coef1)
    {
        static constexpr std::size_t L = avx_lanes;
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

        using Window       = boris::avx::Window<dim, L>;
        auto const dep_box = damn::core::grow(
            layout.cells, std::decay_t<decltype(layout)>::options.field_ghost_width);
        auto const reset = [&](Window& win, auto const& cell) {
            win.reset(cell, dep_box);
            win.deposits = isIn(cell, boxing.nonLevelGhostBox);
        };
        auto const flush = [&](Window const& win) { win.flush(rhoP, flux); };

        auto const push = boris::avx::push<type, mode, Interpolator_t, L, record>(
            em, layout, boxing, halfdt, coef1, rhoP, flux);
        auto const crossed = [&](std::size_t const i, auto const& from, auto const& to) {
            particles.add_crosser(i, from, to);
        };
        auto const block = [&](std::size_t const i0, std::size_t const n, auto const* g,
                               auto const& cell, Window* win) {
            push(boris::avx::columns(particles), i0, n, g, cell, win, crossed);
        };

        using Gather_t                 = CellGatherV<dim, L>;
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
#endif // MKN_WITH_MKN_AVX
};

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_MOVING_HPP
