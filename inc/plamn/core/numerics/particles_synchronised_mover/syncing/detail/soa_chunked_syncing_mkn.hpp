#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_SOA_CHUNKED_SYNCING_MKN_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_SOA_CHUNKED_SYNCING_MKN_HPP

// SoAChunked in unified memory: the sync on the device, a kernel per array:
//  doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md

#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/particle_components.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/logger.hpp" // IWYU pragma: keep (DAMN_LOG_SCOPE: CUDA builds)
#include "damn/core/memory/allocators.hpp"
#include "damn/core/operators.hpp"

#include "mkn/gpu.hpp"
#include "mkn/gpu/def.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace plamn::core
{

namespace detail
{
    // PostMoveSyncCells' fates, for a kernel: the boxing's boxes copied into fixed arrays
    template<std::size_t dim>
    struct DeviceSyncCells
    {
        using Box_t                            = damn::core::Box<int, dim>;
        static constexpr std::size_t max_boxes = 64;

        Box_t domain, ghost;
        std::array<Box_t, max_boxes> non_level_ghost{};
        std::uint32_t n_non_level_ghost = 0;

        explicit DeviceSyncCells(auto const& boxing)
            : domain{boxing.domainBox}
            , ghost{boxing.ghostBox}
        {
            auto const copy = [](auto const& from, auto& to, std::uint32_t& n) {
                if (from.size() > max_boxes)
                    throw std::runtime_error("DeviceSyncCells: more boxes than max_boxes");
                for (auto const& b : from)
                    to[n++] = b;
            };
            copy(boxing.nonLevelGhostBox, non_level_ghost, n_non_level_ghost);
        }

        static bool in_any(auto const& p, auto const& boxes, std::uint32_t const n) DAMN_ALL
        {
            for (std::uint32_t i = 0; i < n; ++i)
                if (isIn(p, boxes[i]))
                    return true;
            return false;
        }
        bool owned(auto const& p) const DAMN_ALL { return isIn(p, domain); }
        bool to_patch_ghost(auto const& p) const DAMN_ALL
        {
            return isIn(p, domain) or in_any(p, non_level_ghost, n_non_level_ghost);
        }
        bool keep_level_ghost(auto const& p) const DAMN_ALL
        {
            return !isIn(p, domain) and isIn(p, ghost)
                   and !in_any(p, non_level_ghost, n_non_level_ghost);
        }
    };

    // a SoA array's columns as plain pointers (device copyable: no tuple), from its
    //  components (addresses only, nothing read on the host)
    template<std::size_t dim>
    struct ColumnPointers
    {
        double* weight;
        std::array<int*, dim> iCell;
        std::array<double*, dim> delta;
        std::array<double*, 3> v;

        static ColumnPointers of(auto& particles)
        {
            auto const c = core::components(particles);
            ColumnPointers p{};
            p.weight = c.weight.data(); // data(): an empty array's spans hold null
            for (std::size_t d = 0; d < dim; ++d)
            {
                p.iCell[d] = c.iCell[d].data();
                p.delta[d] = c.delta[d].data();
            }
            for (std::size_t d = 0; d < 3; ++d)
                p.v[d] = c.v[d].data();
            return p;
        }

        static ColumnPointers of_columns(auto& v) // a column set's (the scratch: no components)
        {
            ColumnPointers p{};
            p.weight = v.weight_.data();
            for (std::size_t d = 0; d < dim; ++d)
            {
                p.iCell[d] = v.iCell_[d].data();
                p.delta[d] = v.delta_[d].data();
            }
            for (std::size_t d = 0; d < 3; ++d)
                p.v[d] = v.v_[d].data();
            return p;
        }

        // slot i a gap of cell's chunk: weight 0, the cell, at rest
        void filler(std::size_t const i, auto const& cell) const DAMN_ALL
        {
            weight[i] = 0;
            for (std::size_t d = 0; d < dim; ++d)
            {
                iCell[d][i] = cell[d];
                delta[d][i] = 0;
            }
            for (std::size_t d = 0; d < 3; ++d)
                v[d][i] = 0;
        }

        // slot to of this = slot i of from
        void assign(std::size_t const to, ColumnPointers const& from,
                    std::size_t const i) const DAMN_ALL
        {
            weight[to] = from.weight[i];
            for (std::size_t d = 0; d < dim; ++d)
            {
                iCell[d][to] = from.iCell[d][i];
                delta[d][to] = from.delta[d][i];
            }
            for (std::size_t d = 0; d < 3; ++d)
                v[d][to] = from.v[d][i];
        }
    };

    // a slot's fate after a push: stays, moves (to the first or second destination), or deleted
    enum class Fate : chunk_offset_t { stays = 0, first = 1, second = 2, deleted = 3 };

    // src's particles by fate(cell) on the device: those moving appended to first / second (in no
    //  particular order), those moving or deleted weight 0 in src (the following sort drops them)
    template<typename Particles_t>
    void move_by_fate(Particles_t& src, auto const fate, Particles_t* const first,
                      Particles_t* const second)
    {
        static constexpr auto dim = Particles_t::dimension;
        using Op            = damn::core::Operators<chunk_offset_t, /*atomic=*/true, /*GPU=*/true>;
        std::size_t const n = src.size();
        if (n == 0)
            return;
        src.slots_.resize(n, /*copy=*/false);
        src.counts_.resize(6, /*copy=*/false);
        auto* const fates  = src.slots_.data();
        auto* const counts = src.counts_.data(); // [1], [2]: movers; [4], [5]: cursors
        auto const columns = [](auto& ps) { return ColumnPointers<dim>::of(ps); };
        auto const s       = columns(src);
        auto const* weight = s.weight;
        damn::kernel::launch(6, [=] DAMN_ALL() mutable { counts[damn::kernel::idx()] = 0; });
        damn::kernel::launch(n, [=] DAMN_ALL() mutable {
            auto const i = damn::kernel::idx();
            if (weight[i] == 0) // a gap
            {
                fates[i] = static_cast<chunk_offset_t>(Fate::stays);
                return;
            }
            damn::core::Point<int, dim> cell;
            for (std::size_t d = 0; d < dim; ++d)
                cell[d] = s.iCell[d][i];
            auto const f = static_cast<chunk_offset_t>(fate(cell));
            fates[i]     = f;
            if (f == 1 or f == 2)
                Op{counts[f]}.increment_return_old();
        });
        // a memcpy, not a host read: a host fault on counts unmaps src's columns from the device,
        //  the next kernel faults them back (~0.7 ms at 1e5 particles)
        std::array<chunk_offset_t, 2> movers{};
        mkn::gpu::take(counts + 1, movers.data(), 2);
        std::size_t const n_first = movers[0], n_second = movers[1];
        auto const grow = [](Particles_t* const dst, std::size_t const k) {
            std::size_t const offset = dst ? dst->size() : 0;
            if (dst and k)
                dst->resize(offset + k);
            return offset;
        };
        std::size_t const off_first = grow(first, n_first), off_second = grow(second, n_second);
        auto const f1 = columns(first ? *first : src), f2 = columns(second ? *second : src);
        damn::kernel::launch(n, [=] DAMN_ALL() mutable {
            auto const i = damn::kernel::idx();
            auto const f = fates[i];
            if (f == static_cast<chunk_offset_t>(Fate::stays))
                return;
            if (f == 1 or f == 2)
            {
                auto const slot = Op{counts[3 + f]}.increment_return_old();
                auto const to   = (f == 1 ? off_first : off_second) + slot;
                (f == 1 ? f1 : f2).assign(to, s, i);
            }
            s.weight[i] = 0; // moved or deleted: dropped by the sort
        });
    }

    // a sorted domain with gaps, after a push that wrote its moves (ChunkMove, slots_): only the
    //  slots that changed cell are touched. Leavers to the patch ghosts (or deleted), the chunks
    //  that lost particles compacted, the movers into their cell's gap; a mover with no room is
    //  appended, which unsorts the domain: the mover's on_moved then sorts it (the gaps laid out
    //  again). Two waits: the classification's counts, the overflow. False (nothing changed but
    //  the codes read: the caller's sync to take) if a slot moved more than a cell, or without a
    //  CUDA device (the compaction's warps of 32)
    template<typename Particles_t>
    bool resettle_on_device(Particles_t& domain, Particles_t& patchGhost, auto const& cells)
    {
#if !(DAMN_HAVE_MKN_GPU_HW and MKN_GPU_CUDA)
        return false;
#else
        DAMN_LOG_SCOPE(2, "SoAChunked::resettle_on_device");
        static constexpr auto dim = Particles_t::dimension;
        using Op            = damn::core::Operators<chunk_offset_t, /*atomic=*/true, /*GPU=*/true>;
        using Launcher      = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
        std::size_t const n = domain.size();
        if (n == 0)
            return true;
        auto const shell     = domain.shell();
        std::size_t const nc = shell.size();
        domain.counts_.resize(4, /*copy=*/false);
        domain.movers_.resize(n, /*copy=*/false);
        domain.dirty_.resize(nc, /*copy=*/false);
        // [0] movers, [1] leavers, [2] far, [3] overflow
        auto* const counts = domain.counts_.data();
        auto* const movers = domain.movers_.data(); // movers from the front, leavers from the back
        auto* const dirty  = domain.dirty_.data();
        auto const* codes  = domain.slots_.data();
        auto const d       = ColumnPointers<dim>::of(domain);

        Launcher{nc}([=] DAMN_ALL() {
            auto const c = damn::kernel::idx();
            if (c < nc)
                dirty[c] = 0;
            if (c < 4)
                counts[c] = 0;
        });
        Launcher{n}([=] DAMN_ALL() { // the slots that moved: their fates, their old chunks
            auto const i = damn::kernel::idx();
            if (i >= n or d.weight[i] == 0 or codes[i] == 0)
                return;
            if (codes[i] == ChunkMove::far)
            {
                counts[2] = 1;
                return;
            }
            damn::core::Point<int, dim> cell, from;
            for (std::size_t k = 0; k < dim; ++k)
                cell[k] = d.iCell[k][i];
            from = cell;
            ChunkMove::origin<dim>(from, codes[i]);
            dirty[Chunks<dim>::flat(shell, from)] = 1;
            if (cells.owned(cell))
                movers[Op{counts[0]}.increment_return_old()] = static_cast<chunk_offset_t>(i);
            else if (cells.to_patch_ghost(cell))
                movers[n - 1 - Op{counts[1]}.increment_return_old()]
                    = static_cast<chunk_offset_t>(i);
            else
                d.weight[i] = 0; // deleted: a hole the compaction drops
        });
        std::array<chunk_offset_t, 3> c{};
        mkn::gpu::take(counts, c.data(), 3);
        if (c[2]) // a slot moved more than a cell: the caller's sync and the full sort
            return false;
        std::size_t const n_movers = c[0], n_leavers = c[1];

        // the leavers appended to the patch ghosts, the movers staged (the compaction overwrites
        //  their slots), both holes in the domain
        std::size_t const off = patchGhost.size();
        if (n_leavers)
            patchGhost.resize(off + n_leavers);
        auto& staged = domain.scratch_;
        std::apply([&](auto&... col) { (col.resize(n_movers, /*copy=*/false), ...); },
                   staged.as_tuple());
        auto const pg = ColumnPointers<dim>::of(n_leavers ? patchGhost : domain);
        auto const st = ColumnPointers<dim>::of_columns(staged);
        Launcher{n_movers + n_leavers}([=] DAMN_ALL() {
            auto const k = damn::kernel::idx();
            if (k < n_movers)
            {
                st.assign(k, d, movers[k]);
                d.weight[movers[k]] = 0;
            }
            else if (k < n_movers + n_leavers)
            {
                auto const j = k - n_movers;
                pg.assign(off + j, d, movers[n - 1 - j]);
                d.weight[movers[n - 1 - j]] = 0;
            }
        });

        // the chunks that lost particles compacted: their live ones first, the rest gap
        auto* const sizes    = domain.sizes_.data();
        auto const* starts   = domain.starts_data();
        auto const* capacity = domain.gaps_.data(); // the sort's particles + gap per cell
        auto const cell_at   = [=] DAMN_ALL(std::size_t f) {
            std::array<int, dim> cell;
            for (std::size_t k = dim; k-- > 0;)
            {
                auto const e = static_cast<std::size_t>(shell.upper[k] - shell.lower[k] + 1);
                cell[k]      = shell.lower[k] + static_cast<int>(f % e);
                f /= e;
            }
            return cell;
        };
        // a warp per chunk that lost particles: its holes in front of its new end filled with
        //  its live particles behind it (paired by rank, 32 a round), the rest gap
        Launcher{nc * 32}([=] DAMN_ALL() {
            __shared__ chunk_offset_t sources[32][32]; // a warp's round: rank -> source slot
            auto const i    = damn::kernel::idx();
            auto const f    = i / 32;
            auto const lane = static_cast<std::uint32_t>(threadIdx.x % 32);
            auto* const src = sources[(threadIdx.x / 32) % 32];
            if (f >= nc or !dirty[f]) // the whole warp
                return;
            std::size_t const s = starts[f], e = s + sizes[f];
            std::size_t holes = 0;
            for (std::size_t j = s + lane; j < e + lane; j += 32)
                holes += __popc(__ballot_sync(0xffffffff, j < e and d.weight[j] == 0));
            std::size_t const b = e - holes; // the new end
            std::size_t fc = s, tc = b;      // the next slots to look at, front and tail
            auto const nth = [](std::uint32_t bits, std::uint32_t r) { // the lane of set bit r
                for (std::uint32_t k = 0; k < r; ++k)
                    bits &= bits - 1;
                return static_cast<std::uint32_t>(__ffs(static_cast<int>(bits)) - 1);
            };
            while (fc < b)
            {
                std::size_t const fj = fc + lane, tj = tc + lane;
                bool const hole        = fj < b and d.weight[fj] == 0;
                bool const live        = tj < e and d.weight[tj] != 0;
                auto const hb          = __ballot_sync(0xffffffff, hole);
                auto const lb          = __ballot_sync(0xffffffff, live);
                auto const below       = (1u << lane) - 1u;
                std::uint32_t const nh = __popc(hb), nl = __popc(lb);
                std::uint32_t const m = nh < nl ? nh : nl;
                if (live and std::uint32_t(__popc(lb & below)) < m)
                    src[__popc(lb & below)] = static_cast<chunk_offset_t>(tj);
                __syncwarp();
                if (hole and std::uint32_t(__popc(hb & below)) < m)
                    d.assign(fj, d, src[__popc(hb & below)]);
                __syncwarp();
                // past the window when all its holes (lives) were paired, else past the last
                //  one paired (none: stays)
                fc = m == nh ? fc + 32 : (m == 0 ? fc : fc + nth(hb, m - 1) + 1);
                tc = m == nl ? tc + 32 : (m == 0 ? tc : tc + nth(lb, m - 1) + 1);
            }
            auto const cell = cell_at(f);
            for (std::size_t j = b + lane; j < e; j += 32)
                d.filler(j, cell);
            if (lane == 0)
                sizes[f] = static_cast<chunk_offset_t>(b - s);
        });

        // the movers into their cell's gap; no room: kept staged, counted
        Launcher{n_movers}([=] DAMN_ALL() {
            auto const k = damn::kernel::idx();
            if (k >= n_movers)
                return;
            damn::core::Point<int, dim> cell;
            for (std::size_t q = 0; q < dim; ++q)
                cell[q] = st.iCell[q][k];
            auto const f    = Chunks<dim>::flat(shell, cell);
            auto const slot = Op{sizes[f]}.increment_return_old();
            if (slot < capacity[f])
            {
                d.assign(starts[f] + slot, st, k);
                st.weight[k] = 0; // placed
            }
            else
                Op{counts[3]}.increment_return_old();
        });
        chunk_offset_t overflow = 0;
        mkn::gpu::take(counts + 3, &overflow, 1);
        if (overflow)
        { // the chunks past their capacity: back to it; the staged movers left (weight != 0)
          //  appended, the domain unsorted: its on_moved lays it out again
            Launcher{nc}([=] DAMN_ALL() {
                if (auto const f = damn::kernel::idx(); f < nc and sizes[f] > capacity[f])
                    sizes[f] = capacity[f];
            });
            std::size_t const at = domain.size();
            domain.resize(at + n_movers); // unsorts
            auto const grown = ColumnPointers<dim>::of(domain);
            Launcher{n_movers}([=] DAMN_ALL() {
                if (auto const k = damn::kernel::idx(); k < n_movers)
                    grown.assign(at + k, st, k); // a placed one's weight 0: a hole, dropped
            });
            mkn::gpu::sync();
        }
        return true;
#endif
    }

    // the level ghosts the domain owns (entering it) into its cell's gap, weight 0 in the level
    //  ghosts once placed; no room: left there, the following move_by_fate appends them
    template<typename Particles_t>
    void insert_entering(Particles_t& levelGhost, Particles_t& domain, auto const& cells)
    {
        static constexpr auto dim = Particles_t::dimension;
        using Op            = damn::core::Operators<chunk_offset_t, /*atomic=*/true, /*GPU=*/true>;
        using Launcher      = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
        std::size_t const n = levelGhost.size();
        if (n == 0
            or domain.size() == 0) // an emptied domain's gaps are stale: move_by_fate appends
            return;
        auto const shell     = domain.shell();
        auto* const sizes    = domain.sizes_.data();
        auto const* starts   = domain.starts_data();
        auto const* capacity = domain.gaps_.data();
        auto const d         = ColumnPointers<dim>::of(domain);
        auto const lg        = ColumnPointers<dim>::of(levelGhost);
        Launcher{n}([=] DAMN_ALL() {
            auto const i = damn::kernel::idx();
            if (i >= n or lg.weight[i] == 0)
                return;
            damn::core::Point<int, dim> cell;
            for (std::size_t k = 0; k < dim; ++k)
                cell[k] = lg.iCell[k][i];
            if (!cells.owned(cell))
                return;
            auto const f    = Chunks<dim>::flat(shell, cell);
            auto const slot = Op{sizes[f]}.increment_return_old();
            if (slot < capacity[f])
            {
                d.assign(starts[f] + slot, lg, i);
                lg.weight[i] = 0;
            }
            else
                Op{sizes[f]} -= chunk_offset_t{1}; // no room: the slot given back
        });
    }
} // namespace detail

// on the device (no host access to the particles): one kernel per array classifies its slots by
//  cell (PostMoveSyncCells' rules), the movers appended to their array, the rest left as gaps for
//  the following sort (on_moved) to drop
template<typename Particles_t>
    requires(Particles_t::layout_mode == LayoutMode::SoAChunked
             and Particles_t::alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
void synced_on_move(Particles_t& domain, Particles_t& patchGhost, Particles_t& levelGhost,
                    auto const& boxing)
{
    using detail::Fate;
    detail::DeviceSyncCells<Particles_t::dimension> const cells{boxing};
    // a sorted domain with gaps: only its movers touched (the push's ChunkMove codes), the level
    //  ghosts it owns into its gaps; else every slot classified, the chunks stale (cells changed,
    //  holes): the following on_moved sorts it
    if (domain.sorted() and domain.has_slack()
        and detail::resettle_on_device(domain, patchGhost, cells))
        detail::insert_entering(levelGhost, domain, cells);
    else
    { // the domain's: owned stay, else to the patch ghosts or deleted
        detail::move_by_fate(
            domain,
            [=] DAMN_ALL(auto const& p) {
                return cells.owned(p) ? Fate::stays
                                      : (cells.to_patch_ghost(p) ? Fate::first : Fate::deleted);
            },
            &patchGhost, static_cast<Particles_t*>(nullptr));
        domain.unsort();
    }
    // the level ghosts': owned to the domain, still in the level ghost layer stay, else to the
    //  patch ghosts or deleted
    detail::move_by_fate(
        levelGhost,
        [=] DAMN_ALL(auto const& p) {
            if (cells.owned(p))
                return Fate::second;
            if (cells.keep_level_ghost(p))
                return Fate::stays;
            return cells.to_patch_ghost(p) ? Fate::first : Fate::deleted;
        },
        &patchGhost, &domain);
}

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_SOA_CHUNKED_SYNCING_MKN_HPP
