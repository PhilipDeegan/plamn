#ifndef PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_ON_DEVICE_HPP
#define PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_ON_DEVICE_HPP

// SoAChunked on the device (GPU_UNIFIED): column views a kernel captures, the push's record of
//  where each slot went (a key per slot), arrivals appended in batches (ranked, reserved, placed):
//  doc/core/data/particles/mutators/chunked.md

#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particle_spec.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (launchers: GPU builds)
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/operators.hpp"
#include "damn/core/operators.hpp"

#include "mkn/gpu.hpp"
#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

namespace plamn::core::chunked
{
// a slot's key after a push (the array's slots_ until its sync): its cell's (flat in the shell)
//  when it changed cell, else one of these
chunk_offset_t constexpr static stayed     = std::numeric_limits<chunk_offset_t>::max();
chunk_offset_t constexpr static left_shell = stayed - 1; // dropped

// the columns of a SoAChunked array (or its scratch) as plain pointers: device copyable. The
//  components stored as spec's (particle_spec.hpp): read into a Particle (doubles) once, written
//  back once
template<std::size_t dim, ParticleSpec spec = {}>
struct DeviceColumns
{
    using delta_t = component_t<spec.delta>;
    using v_t     = component_t<spec.v>;

    std::size_t constexpr static columns = 1 + dim + 3; // weight, delta, v

    double* weight;
    std::array<delta_t*, dim> delta;
    std::array<v_t*, 3> v;

    // fn(k, column) for each column, k its index in columns: copies of stored values (any type)
    void each(auto&& fn) const DAMN_ALL
    {
        fn(0, weight);
        for (std::size_t d = 0; d < dim; ++d)
            fn(1 + d, delta[d]);
        for (std::size_t d = 0; d < 3; ++d)
            fn(1 + dim + d, v[d]);
    }

    // fn(mine, theirs) for each column pair of this and that (the same layout)
    void each(DeviceColumns const& that, auto&& fn) const DAMN_ALL
    {
        fn(weight, that.weight);
        for (std::size_t d = 0; d < dim; ++d)
            fn(delta[d], that.delta[d]);
        for (std::size_t d = 0; d < 3; ++d)
            fn(v[d], that.v[d]);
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
            store_delta(delta[d][i], p.delta()[d]);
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

// an array's, or its scratch's, columns
template<typename Columns>
auto device_columns(Columns& columns)
{
    DeviceColumns<Columns::dimension, Columns::spec> c{};
    c.weight = columns.weight_.data();
    for (std::size_t d = 0; d < Columns::dimension; ++d)
        c.delta[d] = columns.delta_[d].data();
    for (std::size_t d = 0; d < 3; ++d)
        c.v[d] = columns.v_[d].data();
    return c;
}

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

// the slot of a chunk's r-th arrival (its room reserved: head room h, starts s, size z): before
//  the chunk while its head room lasts, after it beyond
MKN_KUL_FN_SIG_ALL_RET inline std::size_t arrival_slot(chunk_offset_t const s,
                                                       chunk_offset_t const z,
                                                       chunk_offset_t const h, std::size_t const r)
{
    return r < h ? s - h + r : s + z + (r - h);
}

// n arrivals written into their reserved room: the chunks take them (each its head and tail
//  room), the array its n particles more
template<typename Particles_t>
void adopt_arrivals([[maybe_unused]] Particles_t& dst, [[maybe_unused]] std::size_t const n)
{
    DAMN_WITH_MKN_GPU({
        using Launcher          = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
        std::size_t const cells = dst.shell().size();
        auto const v            = dst.layout_.view();
        auto* const st          = v.starts;
        auto* const sz          = v.sizes;
        auto* const hr          = v.head;
        auto* const tr          = v.tail;
        dst.total_size_ += n;
        Launcher{cells}([=] DAMN_ALL() {
            auto const c = damn::kernel::idx();
            if (c >= cells)
                return;
            st[c] -= hr[c];
            sz[c] += hr[c] + tr[c];
            hr[c] = tr[c] = 0;
        });
    });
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
        using Op       = damn::core::Operators<chunk_offset_t, /*atomic=*/true, /*GPU=*/true>;
        using Launcher = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
        std::size_t const cells = dst.shell().size();
        if (dst.layout_.spans() != cells) // never laid out: no chunks yet
            dst.layout_.resize(cells);
        auto const state     = dst.layout_.state(); // its arrivals none (none expected)
        auto* const arrivals = state.arrivals;
        Launcher{n}([=] DAMN_ALL() {
            if (auto const k = damn::kernel::idx(); k < n)
                ranks[k] = Op{arrivals[key_at(k)]}.increment_return_old();
        });
        *state.expected = true;
        dst.reserve_arrivals(); // the room per chunk: its head and tail room
        auto const v          = dst.layout_.view();
        auto const d          = device_columns(dst);
        auto const* starts    = v.starts;
        auto const* sizes     = v.sizes;
        auto const* head_room = v.head;
        Launcher{n}([=] DAMN_ALL() {
            auto const k = damn::kernel::idx();
            if (k >= n)
                return;
            auto const c = key_at(k);
            write(d, arrival_slot(starts[c], sizes[c], head_room[c], ranks[k]), k);
        });
    });
    adopt_arrivals(dst, n);
}

// items generated on the device appended to dst (GPU_UNIFIED), none stored between: source j of
//  m generates its items by gen(j, fn), calling fn(key, put) for each in the same order every
//  call (key: its chunk's, of dst's shell; put(dst columns, slot) writes it); first[j] its first
//  item of n in all (an exclusive scan of the sources' counts); ranks: n of scratch. Each ranked
//  in its chunk (an atomic per item), the room reserved (dst.reserve_arrivals), then generated
//  again and written: before the chunk while its head room lasts, after it beyond
template<typename Particles_t, typename Gen, typename First>
void append_generated_on_device([[maybe_unused]] Particles_t& dst,
                                [[maybe_unused]] std::size_t const m, std::size_t const n,
                                [[maybe_unused]] Gen const& gen,
                                [[maybe_unused]] First const* const first,
                                [[maybe_unused]] chunk_offset_t* const ranks)
{
    if (n == 0)
        return;
    DAMN_WITH_MKN_GPU({
        using Op       = damn::core::Operators<chunk_offset_t, /*atomic=*/true, /*GPU=*/true>;
        using Launcher = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
        std::size_t const cells = dst.shell().size();
        if (dst.layout_.spans() != cells) // never laid out: no chunks yet
            dst.layout_.resize(cells);
        auto const state     = dst.layout_.state(); // its arrivals none (none expected)
        auto* const arrivals = state.arrivals;
        Launcher{m}([=] DAMN_ALL() {
            auto const j = damn::kernel::idx();
            if (j >= m)
                return;
            auto i = static_cast<std::size_t>(first[j]);
            gen(j, [&](std::size_t const key, auto const&) {
                ranks[i++] = Op{arrivals[key]}.increment_return_old();
            });
        });
        *state.expected = true;
        dst.reserve_arrivals(); // the room per chunk: its head and tail room
        auto const v          = dst.layout_.view();
        auto const d          = device_columns(dst);
        auto const* starts    = v.starts;
        auto const* sizes     = v.sizes;
        auto const* head_room = v.head;
        Launcher{m}([=] DAMN_ALL() {
            auto const j = damn::kernel::idx();
            if (j >= m)
                return;
            auto i = static_cast<std::size_t>(first[j]);
            gen(j, [&](std::size_t const key, auto const& put) {
                put(d, arrival_slot(starts[key], sizes[key], head_room[key], ranks[i++]));
            });
        });
    });
    adopt_arrivals(dst, n);
}

// cells' particles to append: cells of them, particles in all, cell j's count_at(j) into the chunk
//  of key_at(j) (keys of dst's shell, every cell its own), written by write: its p-th by
//  write(dst columns, slot, j, p) (append_cells_on_device), or all of them in order by
//  write(dst columns, slot_at, j), the p-th into slot_at(p) (append_cells_in_order_on_device); all
//  device callable
template<typename KeyAt, typename CountAt, typename Write>
struct AppendCells
{
    std::size_t cells, particles;
    KeyAt key_at;
    CountAt count_at;
    Write write;
};

// the room for a's cells' particles reserved in dst (GPU_UNIFIED) on the device: each cell's
//  count its chunk's arrivals (no atomic per particle), then the room per chunk (its head and
//  tail room)
template<typename Particles_t, typename... Fns>
void reserve_cells_on_device([[maybe_unused]] Particles_t& dst,
                             [[maybe_unused]] AppendCells<Fns...> const& a)
{
    DAMN_WITH_MKN_GPU({
        using Launcher          = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
        std::size_t const cells = dst.shell().size();
        if (dst.layout_.spans() != cells) // never laid out: no chunks yet
            dst.layout_.resize(cells);
        auto const state     = dst.layout_.state(); // its arrivals none (none expected)
        auto* const arrivals = state.arrivals;
        auto const m         = a.cells;
        auto const key_at    = a.key_at;
        auto const count_at  = a.count_at;
        Launcher{m}([=] DAMN_ALL() {
            if (auto const j = damn::kernel::idx(); j < m)
                arrivals[key_at(j)] = static_cast<chunk_offset_t>(count_at(j));
        });
        *state.expected = true;
        dst.lay_out_arrivals(); // a first fill: no sort
    });
}

// a's cells' particles appended to dst (GPU_UNIFIED) on the device, each cell's count known (its
//  room reserved: reserve_cells_on_device), then a team of lanes a cell (teams striding the cells,
//  none competing for one), its lanes over its particles: consecutive slots, the writes coalesced
template<typename Particles_t, typename... Fns>
void append_cells_on_device([[maybe_unused]] Particles_t& dst,
                            [[maybe_unused]] AppendCells<Fns...> const& a)
{
    if (a.cells == 0)
        return;
    DAMN_WITH_MKN_GPU({
        using Launcher      = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
        auto const m        = a.cells;
        auto const key_at   = a.key_at;
        auto const count_at = a.count_at;
        auto const write    = a.write;
        reserve_cells_on_device(dst, a);
        auto const v                       = dst.layout_.view();
        auto const d                       = device_columns(dst);
        auto const* starts                 = v.starts;
        auto const* sizes                  = v.sizes;
        auto const* head_room              = v.head;
        std::size_t constexpr static lanes = 32;
        std::size_t const teams            = (std::min)(m, std::size_t{1} << 16);
        Launcher{teams * lanes}([=] DAMN_ALL() {
            auto const g = damn::kernel::idx();
            if (g >= teams * lanes)
                return;
            for (std::size_t j = g / lanes; j < m; j += teams)
            {
                auto const c = key_at(j);
                auto const s = starts[c], z = sizes[c], h = head_room[c];
                for (std::size_t p = g % lanes, e = count_at(j); p < e; p += lanes)
                    write(d, arrival_slot(s, z, h, p), j, p);
            }
        });
    });
    adopt_arrivals(dst, a.particles);
}

// a's cells' particles appended to dst (GPU_UNIFIED) on the device, a thread a cell writing its
//  particles in order (particles a cell draws one after the other from a stream): its room
//  reserved (reserve_cells_on_device), then write(dst columns, slot_at, j)
template<typename Particles_t, typename... Fns>
void append_cells_in_order_on_device([[maybe_unused]] Particles_t& dst,
                                     [[maybe_unused]] AppendCells<Fns...> const& a)
{
    if (a.cells == 0)
        return;
    DAMN_WITH_MKN_GPU({
        using Launcher    = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
        auto const m      = a.cells;
        auto const key_at = a.key_at;
        auto const write  = a.write;
        reserve_cells_on_device(dst, a);
        auto const v          = dst.layout_.view();
        auto const d          = device_columns(dst);
        auto const* starts    = v.starts;
        auto const* sizes     = v.sizes;
        auto const* head_room = v.head;
        Launcher{m}([=] DAMN_ALL() {
            auto const j = damn::kernel::idx();
            if (j >= m)
                return;
            auto const c = key_at(j);
            auto const s = starts[c], z = sizes[c], h = head_room[c];
            write(d, [=](std::size_t const p) { return arrival_slot(s, z, h, p); }, j);
        });
    });
    adopt_arrivals(dst, a.particles);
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
            std::size_t const cells = ps.layout_.spans();
            if (cells == 0)
                return;
            auto const shell   = ps.shell();
            auto const cols    = device_columns(ps);
            auto const v       = ps.layout_.view();
            auto const* starts = v.starts;
            auto* const sizes  = v.sizes;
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
            std::size_t const cells = src.layout_.spans();
            if (cells == 0)
                return;
            auto const shell     = src.shell();
            auto const dst_shell = dst.shell(); // the shells may differ: keys in dst's
            auto const* starts   = src.starts_data();
            auto const* sizes    = src.sizes_data();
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
            auto const from = device_columns(src);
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
    auto const from = device_columns(p.staged_);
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
