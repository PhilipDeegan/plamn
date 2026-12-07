#ifndef PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_ON_DEVICE_HPP
#define PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_ON_DEVICE_HPP

// SoAChunked on the device (GPU_UNIFIED): column views a kernel captures, the push's record of
//  where each slot went (a key per slot), arrivals appended in batches (ranked, reserved, placed):
//  doc/core/data/particles/mutators/chunked.md

#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/particle.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (launchers: GPU builds)
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/operators.hpp"
#include "damn/core/operators.hpp"

#include "mkn/gpu.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace plamn::core::chunked
{
// a slot's key after a push (the array's slots_ until its sync): its cell's (flat in the shell)
//  when it changed cell, else one of these
chunk_offset_t constexpr static stayed     = std::numeric_limits<chunk_offset_t>::max();
chunk_offset_t constexpr static left_shell = stayed - 1; // dropped

// the columns of a SoAChunked array (or its scratch) as plain pointers: device copyable
template<std::size_t dim>
struct DeviceColumns
{
    double* weight;
    std::array<double*, dim> delta;
    std::array<double*, 3> v;

    static DeviceColumns of(auto& columns) // an array, or its scratch: their columns
    {
        DeviceColumns c{};
        c.weight = columns.weight_.data();
        for (std::size_t d = 0; d < dim; ++d)
            c.delta[d] = columns.delta_[d].data();
        for (std::size_t d = 0; d < 3; ++d)
            c.v[d] = columns.v_[d].data();
        return c;
    }

    // slot i as a particle, its cell its chunk's
    Particle<dim> particle(std::size_t const i, auto const& cell) const DAMN_ALL
    {
        Particle<dim> p;
        p.weight() = weight[i];
        for (std::size_t d = 0; d < dim; ++d)
        {
            p.iCell()[d] = cell[d];
            p.delta()[d] = delta[d][i];
        }
        for (std::size_t d = 0; d < 3; ++d)
            p.v()[d] = v[d][i];
        return p;
    }

    // a push's: the motion back (the cell is the key's)
    void store_motion(std::size_t const i, Particle<dim> const& p) const DAMN_ALL
    {
        for (std::size_t d = 0; d < dim; ++d)
            delta[d][i] = p.delta()[d];
        for (std::size_t d = 0; d < 3; ++d)
            v[d][i] = p.v()[d];
    }

    // slot to of this = slot i of from
    void assign(std::size_t const to, DeviceColumns const& from, std::size_t const i) const DAMN_ALL
    {
        weight[to] = from.weight[i];
        for (std::size_t d = 0; d < dim; ++d)
            delta[d][to] = from.delta[d][i];
        for (std::size_t d = 0; d < 3; ++d)
            v[d][to] = from.v[d][i];
    }

    void filler(std::size_t const i) const DAMN_ALL // a gap: weight 0, at rest
    {
        weight[i] = 0;
        for (std::size_t d = 0; d < dim; ++d)
            delta[d][i] = 0;
        for (std::size_t d = 0; d < 3; ++d)
            v[d][i] = 0;
    }
};

// the key of a particle now in cell, its chunk's cell from
template<std::size_t dim>
chunk_offset_t key_of(auto const& shell, auto const& from, auto const& cell) DAMN_ALL
{
    bool same = true, inside = true;
    for (std::size_t d = 0; d < dim; ++d)
    {
        same   = same and cell[d] == from[d];
        inside = inside and cell[d] >= shell.lower[d] and cell[d] <= shell.upper[d];
    }
    if (same)
        return stayed;
    if (!inside)
        return left_shell;
    return static_cast<chunk_offset_t>(Chunks<dim>::flat(shell, cell));
}

// a device push's record (a key per slot in slots_) as the host resettle's crossers (their slot,
//  chunk and new cell): unified memory read on the host, after the push. A particle that left the
//  shell has no cell to go to here: with drop_leavers (level ghosts: out of their shell is out of
//  every box keeping them, as the flat device sync drops them) a cell no box holds, so the
//  resettle gives it away and nothing takes it; else it throws (a domain array's shell reaches
//  past any push)
template<typename Particles_t>
void crossers_from_keys(Particles_t& ps, bool const drop_leavers = false)
{
    static constexpr auto dim = Particles_t::dimension;
    auto const shell          = ps.shell();
    std::array<int, dim> nowhere;
    nowhere.fill(std::numeric_limits<int>::min() / 2);
    ps.crossers_.clear();
    for (std::size_t c = 0; c < ps.sizes_.size(); ++c)
        for (std::size_t j = ps.starts_[c]; j < ps.starts_[c] + ps.sizes_[c]; ++j)
        {
            auto const key = ps.slots_[j];
            if (key == stayed)
                continue;
            if (key == left_shell)
            {
                if (!drop_leavers)
                    throw std::runtime_error(
                        "crossers_from_keys: a particle left its array's shell");
                ps.crossers_.push_back({j, c, nowhere});
                continue;
            }
            ps.crossers_.push_back({j, c, Chunks<dim>::cell(shell, key)});
        }
    ps.crossers_valid_ = true;
}

// n items appended to dst (GPU_UNIFIED) on the device: item k into the chunk of key_at(k) (a key
//  of dst's shell), written by write(dst columns, slot, k); ranks: n of scratch. Each ranked in its
//  chunk (an atomic per item), the room reserved (dst.reserve_arrivals: within each chunk's region,
//  else a lay out), then placed: before the chunk while its head room lasts, after it beyond
template<typename Particles_t>
void append_on_device([[maybe_unused]] Particles_t& dst, std::size_t const n,
                      [[maybe_unused]] auto const& key_at, [[maybe_unused]] auto const& write,
                      [[maybe_unused]] chunk_offset_t* const ranks)
{
    if (n == 0)
        return;
    DAMN_WITH_MKN_GPU({
        static constexpr auto dim = Particles_t::dimension;
        using Op       = damn::core::Operators<chunk_offset_t, /*atomic=*/true, /*GPU=*/true>;
        using Launcher = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
        std::size_t const cells = dst.shell().size();
        dst.arrivals_.resize(cells, /*copy=*/false);
        damn::core::mem::fill<Particles_t::alloc_mode>(dst.arrivals_.data(), cells,
                                                       chunk_offset_t{0});
        auto* const arrivals = dst.arrivals_.data();
        Launcher{n}([=] DAMN_ALL() {
            if (auto const k = damn::kernel::idx(); k < n)
                ranks[k] = Op{arrivals[key_at(k)]}.increment_return_old();
        });
        dst.reserve_arrivals(); // the room per chunk: head_room_ / tail_room_
        auto const d          = DeviceColumns<dim>::of(dst);
        auto const* starts    = dst.starts_.data();
        auto const* sizes     = dst.sizes_.data();
        auto const* head_room = dst.head_room_.data();
        Launcher{n}([=] DAMN_ALL() {
            auto const k = damn::kernel::idx();
            if (k >= n)
                return;
            auto const c = key_at(k);
            auto const r = ranks[k];
            auto const h = head_room[c];
            write(d, r < h ? starts[c] - h + r : starts[c] + sizes[c] + (r - h), k);
        });
        auto* const st = dst.starts_.data();
        auto* const sz = dst.sizes_.data();
        auto* const hr = dst.head_room_.data();
        auto* const tr = dst.tail_room_.data();
        dst.total_size_ += n;
        Launcher{cells}([=] DAMN_ALL() { // the chunks with their arrivals
            auto const c = damn::kernel::idx();
            if (c >= cells)
                return;
            st[c] -= hr[c];
            sz[c] += hr[c] + tr[c];
            hr[c] = tr[c] = 0;
        });
    });
}

// the chunks of the cells drop(cell) (device callable) emptied, their slots gaps: the array's own
//  on the host; on the device a block per chunk fills, then a thread per chunk counts and empties
template<typename Particles_t>
void drop_chunks(Particles_t& ps, auto const& drop)
{
    if constexpr (Particles_t::alloc_mode != damn::AllocatorMode::GPU_UNIFIED)
        ps.drop_chunks(drop);
    else
    {
        DAMN_WITH_MKN_GPU({
            static constexpr auto dim = Particles_t::dimension;
            using Op       = damn::core::Operators<chunk_offset_t, /*atomic=*/true, /*GPU=*/true>;
            using Blocks   = damn::core::gpu::BlockPerLauncher</*sync=*/false>;
            using Launcher = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
            std::size_t const cells = ps.sizes_.size();
            if (cells == 0)
                return;
            auto const shell   = ps.shell();
            auto const cols    = DeviceColumns<dim>::of(ps);
            auto const* starts = ps.starts_.data();
            auto* const sizes  = ps.sizes_.data();
            ps.counts_.resize(1, /*copy=*/false);
            auto* const dropped = ps.counts_.data();
            damn::core::mem::fill<Particles_t::alloc_mode>(dropped, 1, chunk_offset_t{0});
            Blocks{cells}([=] DAMN_ALL() {
                auto const c = Blocks::block_idx();
                if (sizes[c] and drop(Chunks<dim>::cell(shell, c)))
                    for (std::size_t j = Blocks::thread_idx(); j < sizes[c]; j += Blocks::threads())
                        cols.filler(starts[c] + j);
            });
            Launcher{cells}([=] DAMN_ALL() { // after the fills: their sizes read there
                auto const c = damn::kernel::idx();
                if (c < cells and sizes[c] and drop(Chunks<dim>::cell(shell, c)))
                {
                    Op{dropped[0]} += sizes[c];
                    sizes[c] = 0;
                }
            });
            chunk_offset_t n = 0;
            mkn::gpu::take(dropped, &n, 1);
            ps.total_size_ -= n;
        });
    }
}

// the particles of src's chunks of the cells take(cell) (device callable) appended to dst, those
//  chunks emptied in src: the array's own on the host; on the device listed (their slots and
//  keys), appended (append_on_device), dropped
template<typename Particles_t>
void move_chunks(Particles_t& dst, Particles_t& src, auto const& take)
{
    if constexpr (Particles_t::alloc_mode != damn::AllocatorMode::GPU_UNIFIED)
        src.move_chunks(dst, take);
    else
    {
        DAMN_WITH_MKN_GPU({
            static constexpr auto dim = Particles_t::dimension;
            using Op       = damn::core::Operators<chunk_offset_t, /*atomic=*/true, /*GPU=*/true>;
            using Launcher = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
            std::size_t const cells = src.sizes_.size();
            if (cells == 0)
                return;
            auto const shell     = src.shell();
            auto const dst_shell = dst.shell(); // the shells may differ: keys in dst's
            auto const* starts   = src.starts_.data();
            auto const* sizes    = src.sizes_.data();
            src.counts_.resize(2, /*copy=*/false);
            auto* const counts = src.counts_.data(); // [0] the particles, [1] a cursor
            damn::core::mem::fill<Particles_t::alloc_mode>(counts, 2, chunk_offset_t{0});
            Launcher{cells}([=] DAMN_ALL() {
                auto const c = damn::kernel::idx();
                if (c < cells and sizes[c] and take(Chunks<dim>::cell(shell, c)))
                    Op{counts[0]} += sizes[c];
            });
            chunk_offset_t m = 0;
            mkn::gpu::take(counts, &m, 1);
            if (m == 0)
                return;
            src.movers_.resize(3 * std::size_t{m}, /*copy=*/false);
            auto* const slots = src.movers_.data(); // then their keys, then their ranks
            auto* const keys  = slots + m;
            Launcher{cells}([=] DAMN_ALL() {
                auto const c = damn::kernel::idx();
                if (c >= cells or !sizes[c] or !take(Chunks<dim>::cell(shell, c)))
                    return;
                auto const base = Op{counts[1]}.add_return_old(sizes[c]);
                auto const key  = static_cast<chunk_offset_t>(
                    Chunks<dim>::flat(dst_shell, Chunks<dim>::cell(shell, c)));
                for (std::size_t j = 0; j < sizes[c]; ++j)
                {
                    slots[base + j] = static_cast<chunk_offset_t>(starts[c] + j);
                    keys[base + j]  = key;
                }
            });
            auto const from = DeviceColumns<dim>::of(src);
            append_on_device(
                dst, m, [=] DAMN_ALL(std::size_t const k) { return keys[k]; },
                [=] DAMN_ALL(auto const& to, std::size_t const slot, std::size_t const k) {
                    to.assign(slot, from, slots[k]);
                },
                slots + 2 * std::size_t{m});
            drop_chunks(src, take);
        });
    }
}

// damn's device items arrived in staged_ (their cells in incoming_cells_) into their chunks
template<typename Particles_t>
void place_incoming_on_device(Particles_t& p)
{
    std::size_t const n = p.incoming_;
    p.incoming_         = 0;
    if (n == 0)
        return;
    static constexpr auto dim = Particles_t::dimension;
    auto const shell          = p.shell();
    std::array<int const*, dim> cells;
    for (std::size_t d = 0; d < dim; ++d)
        cells[d] = p.incoming_cells_[d].data();
    auto const from = DeviceColumns<dim>::of(p.staged_);
    p.movers_.resize(n, /*copy=*/false);
    append_on_device(
        p, n,
        [=] DAMN_ALL(std::size_t const k) {
            std::array<int, dim> cell;
            for (std::size_t d = 0; d < dim; ++d)
                cell[d] = cells[d][k];
            return static_cast<chunk_offset_t>(Chunks<dim>::flat(shell, cell));
        },
        [=] DAMN_ALL(auto const& to, std::size_t const slot, std::size_t const k) {
            to.assign(slot, from, k);
        },
        p.movers_.data());
}

} // namespace plamn::core::chunked

#endif /* PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_ON_DEVICE_HPP */
