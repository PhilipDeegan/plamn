#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_SOA_CHUNKED_SYNCING_MKN_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_SOA_CHUNKED_SYNCING_MKN_HPP

// SoAChunked in unified memory: the sync on the device, from the push's keys (a slot's cell is
//  its chunk's): doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md

#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/mutators/chunked/on_device.hpp"
#include "plamn/core/data/particles/particles_def.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (launchers: GPU builds)
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/operators.hpp"
#include "damn/core/operators.hpp"

#include "mkn/gpu.hpp"
#include "phlop/timing/scope.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace plamn::core
{

namespace detail
{
    // up to max boxes, by value (captured by a kernel)
    template<std::size_t dim>
    struct FixedBoxes
    {
        using Box_t                      = damn::core::Box<int, dim>;
        static constexpr std::size_t max = 64;

        explicit FixedBoxes(auto const& from)
        {
            if (from.size() > max)
                throw std::runtime_error("FixedBoxes: more than max boxes");
            for (auto const& b : from)
                boxes[n++] = b;
        }
        auto size() const DAMN_ALL { return n; }
        auto& operator[](std::uint32_t const i) const DAMN_ALL { return boxes[i]; }

        std::array<Box_t, max> boxes{};
        std::uint32_t n = 0;
    };

    // any number of boxes in device visible memory, owned elsewhere
    template<std::size_t dim>
    struct BoxSpan
    {
        auto size() const DAMN_ALL { return n; }
        auto& operator[](std::uint32_t const i) const DAMN_ALL { return data[i]; }

        damn::core::Box<int, dim> const* data = nullptr;
        std::uint32_t n                       = 0;
    };

    // PostMoveSyncCells' fates, for a kernel: the boxing's boxes, the non level ghost boxes as
    //  Boxes (FixedBoxes: copied in)
    template<std::size_t dim, typename Boxes = FixedBoxes<dim>>
    struct DeviceSyncCells
    {
        using Box_t = damn::core::Box<int, dim>;

        Box_t domain, ghost;
        Boxes non_level_ghost;

        DeviceSyncCells(auto const& boxing, Boxes const& boxes)
            : domain{boxing.domainBox}
            , ghost{boxing.ghostBox}
            , non_level_ghost{boxes}
        {
        }
        explicit DeviceSyncCells(auto const& boxing)
            requires(std::is_same_v<Boxes, FixedBoxes<dim>>)
            : DeviceSyncCells{boxing, Boxes{boxing.nonLevelGhostBox}}
        {
        }

        static bool in_any(auto const& p, Boxes const& boxes) DAMN_ALL
        {
            for (std::uint32_t i = 0; i < boxes.size(); ++i)
                if (isIn(p, boxes[i]))
                    return true;
            return false;
        }
        bool owned(auto const& p) const DAMN_ALL { return isIn(p, domain); }
        bool to_patch_ghost(auto const& p) const DAMN_ALL
        {
            return isIn(p, domain) or in_any(p, non_level_ghost);
        }
        bool keep_level_ghost(auto const& p) const DAMN_ALL
        {
            return !isIn(p, domain) and isIn(p, ghost) and !in_any(p, non_level_ghost);
        }
    };

    // where a slot that changed cell goes
    enum Destination : chunk_offset_t { to_domain = 0, to_level_ghost, to_patch_ghost, dropped };

#if DAMN_HAVE_MKN_GPU_HW
    // the lanes of a 32 lane group whose pred holds (wave64: the group is the caller's half)
    inline std::uint32_t ballot32(bool const pred) DAMN_DEV
    {
#if MKN_GPU_ROCM
        return static_cast<std::uint32_t>(__ballot(pred) >> (__lane_id() & 32));
#else
        return __ballot_sync(0xffffffffu, pred);
#endif
    }

    // mask without its n lowest set bits
    inline std::uint32_t drop_lowest(std::uint32_t mask, std::uint32_t n) DAMN_DEV
    {
        for (; n > 0; --n)
            mask &= mask - 1;
        return mask;
    }
#endif

#if DAMN_HAVE_MKN_GPU_HW
    // chunk c's holes (weight 0) in [start, start + kept) filled from its particles past
    //  start + kept (kept: its particles), its size kept; the lanes of a warp: windows of 32 slots,
    //  a ballot of the head's holes and one of the tail's particles, the i-th hole taking the i-th
    //  particle, a window read again only once used up
    template<typename Columns>
    void compact_chunk_(Columns const& s, chunk_offset_t const* const starts,
                        chunk_offset_t* const sizes, std::size_t const c,
                        std::uint32_t const lane) DAMN_DEV
    {
        std::size_t const b = starts[c], e = b + sizes[c];
        std::size_t kept = 0;
        for (std::size_t j = b; j < e; j += 32)
            kept += __popc(ballot32(j + lane < e and s.weight[j + lane] != 0));
        std::size_t const m = b + kept; // [b, m) the particles' after
        std::size_t hp = b, tp = m;
        auto holes  = ballot32(hp + lane < m and s.weight[hp + lane] == 0);
        auto movers = ballot32(tp + lane < e and s.weight[tp + lane] != 0);
        while (hp < m)
        {
            if (holes == 0)
            {
                hp += 32;
                holes = ballot32(hp + lane < m and s.weight[hp + lane] == 0);
                continue;
            }
            if (movers == 0)
            {
                tp += 32;
                movers = ballot32(tp + lane < e and s.weight[tp + lane] != 0);
                continue;
            }
            auto const n = static_cast<std::uint32_t>(
                __popc(holes) < __popc(movers) ? __popc(holes) : __popc(movers));
            if ((holes >> lane) & 1u)
                if (auto const r = static_cast<std::uint32_t>(__popc(holes & ((1u << lane) - 1u)));
                    r < n)
                {
                    auto const from = tp + (__ffs(drop_lowest(movers, r)) - 1);
                    s.assign(hp + lane, s, from);
                    s.filler(from);
                }
            holes  = drop_lowest(holes, n);
            movers = drop_lowest(movers, n);
        }
        if (lane == 0)
            sizes[c] = static_cast<chunk_offset_t>(kept);
    }
#endif

    // compact_chunk_ by one thread (mkn.gpu's CPU backend)
    template<typename Columns>
    void compact_chunk_serial_(Columns const& s, chunk_offset_t const* const starts,
                               chunk_offset_t* const sizes, std::size_t const c) DAMN_ALL
    {
        std::size_t j = starts[c], e = starts[c] + sizes[c];
        while (j < e)
        {
            if (s.weight[j] != 0)
            {
                ++j;
                continue;
            }
            while (e > j and s.weight[e - 1] == 0)
                --e;
            if (e > j)
            {
                s.assign(j, s, e - 1);
                s.filler(--e);
            }
        }
        sizes[c] = static_cast<chunk_offset_t>(e - starts[c]);
    }

    // each dirty chunk compacted (compact_chunk_): on the device a warp a chunk
    template<typename Columns>
    void compact_dirty_chunks(Columns const& s, chunk_offset_t const* const starts,
                              chunk_offset_t* const sizes, chunk_offset_t const* const dirty,
                              std::size_t const nc)
    {
        auto const is_dirty
            = [=] DAMN_ALL(std::size_t const c) { return ((dirty[c / 32] >> (c % 32)) & 1u) != 0; };
#if DAMN_HAVE_MKN_GPU_HW
        using Launcher = damn::core::gpu::BlockPerLauncher</*sync=*/false>;
        // a block per dirty word (32 chunks), 8 warps a block, each 4 of its chunks
        std::uint32_t constexpr static threads = 256, warps = threads / 32;
        Launcher{(nc + 31) / 32, threads}([=] DAMN_ALL() {
            auto const t = Launcher::thread_idx();
            for (std::uint32_t k = t / 32; k < 32; k += warps)
            {
                auto const c = static_cast<std::size_t>(Launcher::block_idx()) * 32 + k;
                if (c < nc and is_dirty(c)) // warp uniform
                    compact_chunk_(s, starts, sizes, c, t % 32);
            }
        });
#else // mkn.gpu's CPU backend: a chunk at a time
        using Launcher = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
        Launcher{nc}([=] DAMN_ALL() {
            auto const c = damn::kernel::idx();
            if (c < nc and is_dirty(c))
                compact_chunk_serial_(s, starts, sizes, c);
        });
#endif
    }

    // src (the domain, or the level ghosts) after a REF push (its keys): each particle that
    //  changed cell to its array (fates as PostMoveSyncCells'), or dropped; src's chunks that lost
    //  particles compacted; each array's arrivals ranked, reserved, placed
    template<typename Particles_t>
    void resettle_on_device(Particles_t& src, bool const level_ghosts, Particles_t& domain,
                            Particles_t& levelGhost, Particles_t& patchGhost, auto const& cells)
    {
        DAMN_LOG_SCOPE(2, "SoAChunked::resettle_on_device");
        if (!src.crossers_valid_) // no push since: nothing moved
            return;
        src.crossers_valid_ = false;
        src.size_valid_     = true; // as of the end of this sync
        std::size_t const n = src.slots();
        if (n == 0)
            return;
        DAMN_WITH_MKN_GPU({
            static constexpr auto dim = Particles_t::dimension;
            using Op         = damn::core::Operators<chunk_offset_t, /*atomic=*/true, /*GPU=*/true>;
            using Launcher   = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
            auto const shell = src.shell();
            std::size_t const nc   = shell.size();
            auto const* keys       = src.slots_.data();
            auto const* dirty      = src.dirty_.data();
            auto const* starts     = src.starts_data();
            auto* const sizes      = src.layout_.view().sizes;
            auto const s           = chunked::DeviceColumns<dim>::of(src);
            auto const destination = [=] DAMN_ALL(std::size_t const i) {
                if (keys[i] == chunked::left_shell)
                    return dropped;
                damn::core::Point<int, dim> const cell{Chunks<dim>::cell(shell, keys[i])};
                if (cells.owned(cell))
                    return to_domain;
                if (level_ghosts and cells.keep_level_ghost(cell))
                    return to_level_ghost;
                return cells.to_patch_ghost(cell) ? to_patch_ghost : dropped;
            };

            // 1. the movers per destination: counted, then listed (movers_: n destination keys,
            //  then their ranks in their destination chunk; not the source slots: a lay out of a
            //  destination may move src's slots_)
            src.counts_.resize(7, /*copy=*/false);
            src.movers_.resize(2 * n, /*copy=*/false);
            auto* const counts = src.counts_.data(); // [0..2] per destination, [3..5] cursors,
                                                     //  [6] dropped
            auto* const movers = src.movers_.data();
            damn::core::mem::fill<Particles_t::alloc_mode>(counts, 7, chunk_offset_t{0});
            Launcher{n}([=] DAMN_ALL() {
                auto const i = damn::kernel::idx();
                if (i >= n or keys[i] == chunked::stayed or s.weight[i] == 0)
                    return;
                if (auto const d = destination(i); d != dropped)
                    Op{counts[d]}.increment_return_old();
                else
                    Op{counts[6]}.increment_return_old();
            });
            std::array<chunk_offset_t, 7> per{};
            mkn::gpu::take(counts, per.data(), 7);
            std::array<std::size_t, 3> const offset{0, per[0], per[0] + per[1]};
            std::size_t const n_movers = per[0] + per[1] + per[2];
            src.total_size_ -= n_movers + per[6]; // the arrays they go to count them

            // 2. staged (staged_: a lay out of a destination swaps scratch_), their slots holes
            auto& staged = src.staged_;
            std::apply([&](auto&... col) { (col.resize(n_movers, /*copy=*/false), ...); },
                       staged.as_tuple());
            auto const st = chunked::DeviceColumns<dim>::of(staged);
            Launcher{n}([=] DAMN_ALL() {
                auto const i = damn::kernel::idx();
                if (i >= n or keys[i] == chunked::stayed or s.weight[i] == 0)
                    return;
                if (auto const d = destination(i); d != dropped)
                {
                    auto const k = offset[d] + Op{counts[3 + d]}.increment_return_old();
                    movers[k]    = keys[i];
                    st.assign(k, s, i);
                }
                s.weight[i] = 0; // a hole
            });

            // 3. the chunks that lost particles (the push's dirty bits) compacted: their holes
            //  filled from their tails
            compact_dirty_chunks(s, starts, sizes, dirty, nc);

            // 4. each destination's arrivals ranked, reserved, placed
            auto* const ranks = movers + n;
            auto const append = [&](Particles_t& dst, std::size_t const d) {
                std::size_t const m = per[d];
                if (m == 0)
                    return;
                auto const* list = movers + offset[d];
                auto const from  = st;
                auto const first = offset[d];
                chunked::append_on_device(
                    dst, m, [=] DAMN_ALL(std::size_t const k) { return list[k]; },
                    [=] DAMN_ALL(auto const& to, std::size_t const slot, std::size_t const k) {
                        to.assign(slot, from, first + k);
                    },
                    ranks + first);
            };
            append(domain, to_domain);
            append(levelGhost, to_level_ghost);
            append(patchGhost, to_patch_ghost);
        });
    }
} // namespace detail

// on the device (no host access to the particles): the domain's movers, then the level ghosts',
//  to their arrays from the push's keys; each array's arrivals placed in its gaps (a lay out of it
//  when short of room)
template<typename Particles_t>
    requires(Particles_t::layout_mode == LayoutMode::SoAChunked
             and Particles_t::alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
void synced_on_move(Particles_t& domain, Particles_t& patchGhost, Particles_t& levelGhost,
                    auto const& boxing)
{
    detail::DeviceSyncCells<Particles_t::dimension> const cells{boxing};
    // the domain's movers never go to the level ghosts (level_ghosts false): their keys are read
    //  as the push left them
    detail::resettle_on_device(domain, /*level_ghosts=*/false, domain, levelGhost, patchGhost,
                               cells);
    detail::resettle_on_device(levelGhost, /*level_ghosts=*/true, domain, levelGhost, patchGhost,
                               cells);
}

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_SOA_CHUNKED_SYNCING_MKN_HPP
