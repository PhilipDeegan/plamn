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
#include "damn/core/memory/operators.hpp"
#include "damn/core/operators.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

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
