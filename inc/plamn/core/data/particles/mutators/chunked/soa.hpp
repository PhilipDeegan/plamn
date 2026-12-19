#ifndef PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_SOA_HPP
#define PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_SOA_HPP

// SoAChunked: SoA sorted by cell, with per cell chunks (mutators/chunked.hpp: the chunks'
//  bookkeeping), as AoSMapped is AoS + CellMap. The columns' part: slots moved and written column
//  by column, sort() scattering all columns into a second set of columns, swapped in

#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/mutators/chunked/on_device.hpp"
#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/data/particles/storage/soa.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/operators.hpp"
#include "damn/core/memory/scratch.hpp"
#include "damn/core/vector.hpp"

#include "mkn/gpu.hpp"
#include "mkn/gpu/scan.hpp"
#include "mkn/kul/for.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>


namespace plamn::core
{

template<std::size_t dim>
using SoAChunks = Chunks<dim>;


template<std::size_t dim, auto alloc_mode_, auto _const_ = 0, ParticleSpec spec = {}>
struct SoAChunkedSpan : public SoASpan<dim, alloc_mode_, _const_, /*cells=*/false, spec>
{
    using Super = SoASpan<dim, alloc_mode_, _const_, /*cells=*/false, spec>;
    using box_t = damn::core::Box<int, dim>;

    SoAChunkedSpan() = default;

    template<typename Particles_t>
    SoAChunkedSpan(Particles_t& particles)
        requires(!std::is_same_v<std::remove_const_t<Particles_t>, SoAChunkedSpan>) // not copies
        : Super{particles, 0, particles.slots()}
        , box_{particles.box()}
        , starts_{particles.starts_data()}
        , sizes_{particles.sizes_data()}
        , sorted_{particles.sorted()}
        , total_size_{particles.total_size_}
    {
        if constexpr (requires { particles.layout_; })
            cells_ = particles.layout_.spans();
        else
            cells_ = particles.cells_;
    }

    auto& box() const DAMN_ALL { return box_; }
    auto starts_data() const DAMN_ALL { return starts_; }
    auto sizes_data() const DAMN_ALL { return sizes_; }
    bool sorted() const DAMN_ALL { return sorted_; }

    box_t box_;
    chunk_offset_t const* starts_ = nullptr;
    chunk_offset_t const* sizes_  = nullptr;
    std::size_t cells_            = 0; // the chunks: none before the array's first sort
    bool sorted_                  = false;
    std::size_t total_size_       = 0; // the viewed array's particles
};


// a member holding state between two calls (staging), not part of its owner's value: a copy of
//  the owner starts without it, a move takes it
template<typename T>
struct Transient : T
{
    using T::T;
    Transient() = default;
    Transient(Transient const&)
        : T{}
    {
    }
    Transient(Transient&&) = default;
    Transient& operator=(Transient const&) { return *this; }
    Transient& operator=(Transient&&) = default;
    ~Transient()                      = default;
};

template<std::size_t dim, auto alloc_mode_, ParticleSpec spec = {}>
struct SoAChunkedVector
    : public SoAVector<dim, alloc_mode_, /*cells=*/false, spec>,
      public ChunkState<dim,
                        SoAVector<dim, alloc_mode_, /*cells=*/false, spec>::template container_t,
                        alloc_mode_>
{
    using Super  = SoAVector<dim, alloc_mode_, /*cells=*/false, spec>;
    using Chunks = ChunkState<dim, Super::template container_t, alloc_mode_>;
    using box_t  = damn::core::Box<int, dim>;

    template<typename T>
    using container_t = Super::template container_t<T>;

    SoAChunkedVector(box_t const& box = {}, std::size_t const size = 0)
        : Super(size)
        , Chunks{box}
    {
    }

    bool sorted() const { return this->sorted_ and this->sorted_size_ == Super::size(); }

    Transient<Super> staged_; // the device sync's movers, out of their slots until placed (a
                              //  lay out in between moves the chunks); damn's device items arriving
    Transient<std::array<container_t<int>, dim>> incoming_cells_; // their cells (no iCell column)
    std::size_t incoming_ = 0; // those items, placed by items_appended
};


template<typename Super_>
class SoAChunkedParticles
    : public SoAParticles<Super_>,
      public ChunkedOps<SoAChunkedParticles<Super_>, SoAParticles<Super_>::dimension,
                        SoAParticles<Super_>::alloc_mode>
{
    using Super = SoAParticles<Super_>;
    using Ops   = ChunkedOps<SoAChunkedParticles<Super_>, Super::dimension, Super::alloc_mode>;
    friend Ops;

public:
    auto static constexpr dimension    = Super::dimension;
    auto static constexpr alloc_mode   = Super::alloc_mode;
    auto static constexpr layout_mode  = LayoutMode::SoAChunked;
    auto static constexpr storage_mode = Super::storage_mode;
    // a slot's cell is its chunk's (no iCell column): arrivals are expected and reserved before
    //  they are written (ChunkedOps::reserve_arrivals)
    auto static constexpr cells_in_slots = false;

    using box_t = damn::core::Box<int, dimension>;
    using Ops::nbr_particles_in;
    // the particles (not the gaps' slots), kept as they arrive and leave: between a REF push and
    //  its sync (they are then not counted yet) a host read throws
    std::size_t size() const DAMN_ALL
    {
        if constexpr (requires { this->size_valid_; })
        {
#if !defined(__CUDA_ARCH__) and !defined(__HIP_DEVICE_COMPILE__)
            if (!this->size_valid_)
                throw std::logic_error("SoAChunked::size(): between a push and its sync");
#endif
        }
        return this->total_size_;
    }
    // the slots, gaps included: the columns' length
    std::size_t slots() const DAMN_ALL { return Super::size(); }

    template<typename... Args>
    SoAChunkedParticles(Args&&... args)
        requires std::is_constructible_v<Super, Args&&...>
        : Super{std::forward<Args>(args)...}
    {
    }

    SoAChunkedParticles(SoAChunkedParticles const&)            = default;
    SoAChunkedParticles(SoAChunkedParticles&&)                 = default;
    SoAChunkedParticles& operator=(SoAChunkedParticles const&) = default;
    SoAChunkedParticles& operator=(SoAChunkedParticles&&)      = default;

    void resize(std::size_t const s)
        requires(storage_mode == StorageMode::VECTOR)
    {
        this->unsort();
        Super_::resize(s);
    }

    // into a slot reserved for its cell, or reserved now: one at a time is a lay out whenever
    //  its chunk is full, bulk arrivals expect_arrivals then reserve_arrivals first
    template<typename Particle_t>
    void push_back(Particle_t const& particle)
        requires(storage_mode == StorageMode::VECTOR)
    {
        auto const shell = this->shell();
        damn::core::Point<int, dimension> cell;
        for (std::size_t d = 0; d < dimension; ++d)
            cell[d] = particle.iCell()[d];
        if (!this->reserved_(Chunks<dimension>::flat(shell, cell)))
        {
            this->expect_arrival(cell);
            this->reserve_arrivals();
        }
        this->append_reserved(particle);
    }

    // empty: every chunk empty, nothing to sort (selected from as any sorted array)
    void clear()
        requires(storage_mode == StorageMode::VECTOR)
    {
        Super_::clear();
        this->empty_chunks();
    }

    // one particle: anything with weight()/iCell()/delta()/v(), or Particle_t's arguments
    template<typename... Args>
    void emplace_back(Args&&... args)
        requires(storage_mode == StorageMode::VECTOR)
    {
        if constexpr (sizeof...(Args) == 1)
            push_back(args...);
        else
            push_back(Particle_t{args...});
    }

    // slot i as a particle, its cell its chunk's (for_each_cell)
    Particle<dimension> copy(std::size_t const i, std::array<int, dimension> const& cell) const
    {
        Particle<dimension> p;
        p.weight() = this->weight_[i];
        p.iCell()  = cell;
        for (std::size_t d = 0; d < dimension; ++d)
            p.delta()[d] = this->delta_[d][i];
        for (std::size_t d = 0; d < 3; ++d)
            p.v()[d] = this->v_[d][i];
        return p;
    }

    void reserve(std::size_t const s)
        requires(storage_mode == StorageMode::VECTOR)
    {
        std::apply([&](auto&... column) { ((column.reserve(s)), ...); }, this->as_tuple());
    }

    // the chunks are kept eagerly, as AoSMapped's CellMap: rebuilt after every change
    //  through these hooks (appends, the post push sync), queries assert sorted()
    template<auto type>
    void on_appended()
        requires(storage_mode == StorageMode::VECTOR)
    {
        this->sort();
    }

    template<auto type>
    void on_moved(auto&&... /*stream*/)
        requires(storage_mode == StorageMode::VECTOR)
    {
        this->sort();
    }

    // that's particles appended (e.g. a CPU staging array into GPU_UNIFIED): into an empty array
    //  with the same box, that's columns and chunks copied whole (one bulk copy each); else each
    //  expected, reserved, appended
    template<typename That>
    void append_columns(That const& that)
        requires(storage_mode == StorageMode::VECTOR)
    {
        if (that.size() == 0)
            return;
        if (size() == 0 and that.sorted() and that.box() == this->box())
        {
            auto const copy = [](auto& dst, auto const& src) {
                dst.resize(src.size());
                damn::core::mem::copy<alloc_mode>(dst.data(), src.data(), src.size());
            };
            auto columns            = this->as_tuple();
            auto const that_columns = that.as_tuple();
            mkn::kul::for_N<std::tuple_size_v<decltype(columns)>>(
                [&](auto c) { copy(std::get<c>(columns), std::get<c>(that_columns)); });
            // that's chunks, nothing reserved (not that's regions: the next reservation lays out)
            auto const cells = that.layout_.spans();
            this->layout_.resize(cells);
            auto const v = this->layout_.view();
            damn::core::mem::copy<alloc_mode>(v.starts, that.starts_data(), cells);
            damn::core::mem::copy<alloc_mode>(v.sizes, that.sizes_data(), cells);
            this->layout_.adopt(slots());
            this->crossers_valid_ = false;
            this->sorted_         = true;
            this->sorted_size_    = slots();
            this->total_size_     = that.size();
            return;
        }
        if constexpr (alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
            append_columns_on_device_(that);
        else
        {
            that.for_each_particle([&](auto const& p) { this->expect_arrival(p.iCell()); });
            this->reserve_arrivals();
            that.for_each_particle([&](auto const& p) { this->append_reserved(p); });
        }
    }

    // that (host memory, e.g. a CPU staging array) into this GPU_UNIFIED one: its columns copied
    //  whole into staged_, its particles' slots and keys (in this shell) listed on the host and
    //  copied over, appended on the device
    template<typename That>
    void append_columns_on_device_(That const& that)
    {
        auto staged       = this->staged_.as_tuple();
        auto const theirs = that.as_tuple();
        mkn::kul::for_N<std::tuple_size_v<decltype(staged)>>([&](auto c) {
            auto& column = std::get<c>(staged);
            column.resize(that.slots(), /*copy=*/false);
            damn::core::mem::copy<alloc_mode>(column.data(), std::get<c>(theirs).data(),
                                              that.slots());
        });
        static thread_local std::vector<chunk_offset_t> listed; // slots, then keys
        std::size_t const m = that.size();
        listed.resize(2 * m);
        std::size_t k    = 0;
        auto const shell = this->shell();
        that.for_each_slot([&](std::size_t const i, auto const& cell) {
            listed[k]     = static_cast<chunk_offset_t>(i);
            listed[m + k] = static_cast<chunk_offset_t>(Chunks<dimension>::flat(shell, cell));
            ++k;
        });
        this->movers_.resize(3 * m, /*copy=*/false);
        damn::core::mem::copy<alloc_mode>(this->movers_.data(), listed.data(), 2 * m);
        auto const* const slots = this->movers_.data();
        auto const* const keys  = slots + m;
        auto const from         = chunked::DeviceColumns<dimension>::of(this->staged_);
        chunked::append_on_device(
            *this, m, [=] DAMN_ALL(std::size_t const j) { return keys[j]; },
            [=] DAMN_ALL(auto const& to, std::size_t const slot, std::size_t const j) {
                to.assign(slot, from, slots[j]);
            },
            this->movers_.data() + 2 * m);
    }

private:
    using Particle_t = Particle<dimension>;

    // ChunkedOps' storage hooks (mutators/chunked.hpp): the columns
    double weight_at_(std::size_t const i) const { return this->weight_[i]; }
    void set_weight_(std::size_t const i, double const w) { this->weight_[i] = w; }

    void move_slot_(std::size_t const to, std::size_t const from)
    {
        auto columns = this->as_tuple();
        mkn::kul::for_N<std::tuple_size_v<decltype(columns)>>(
            [&](auto k) { std::get<k>(columns)[to] = std::get<k>(columns)[from]; });
    }

    // n slots of that (an array of this type, host memory) from slot from into slots from to;
    //  unified memory on the host too, after the device's work on both
    void copy_slots_from_(std::size_t const to, SoAChunkedParticles const& that,
                          std::size_t const from, std::size_t const n)
        requires(alloc_mode == damn::AllocatorMode::CPU
                 or alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
    {
        if (n == 0)
            return;
        auto columns            = this->as_tuple();
        auto const that_columns = that.as_tuple();
        mkn::kul::for_N<std::tuple_size_v<decltype(columns)>>([&](auto k) {
            std::copy_n(std::get<k>(that_columns).data() + from, n,
                        std::get<k>(columns).data() + to);
        });
    }

    void write_slot_(std::size_t const i, auto const& p)
    {
        this->weight_[i] = p.weight();
        mkn::kul::for_N<dimension>([&](auto d) { this->delta_[d][i] = p.delta()[d]; });
        mkn::kul::for_N<3>([&](auto d) { this->v_[d][i] = p.v()[d]; });
    }

    void write_filler_(std::size_t const i, std::array<int, dimension> const& /*cell*/)
    {
        this->weight_[i] = 0;
        mkn::kul::for_N<dimension>([&](auto d) { this->delta_[d][i] = 0; });
        mkn::kul::for_N<3>([&](auto d) { this->v_[d][i] = 0; });
    }

    // a kernel's write_filler_: slot i a gap of cell's chunk, through the columns' pointers (the
    //  current ones: taken after a scatter swapped its columns in)
    auto slot_fillers_()
    {
        std::array<double*, dimension> deltas;
        std::array<double*, 3> vs;
        for (std::size_t d = 0; d < dimension; ++d)
            deltas[d] = this->delta_[d].data();
        for (std::size_t d = 0; d < 3; ++d)
            vs[d] = this->v_[d].data();
        auto* const weights = this->weight_.data();
        return [=] DAMN_ALL(std::size_t const i, std::array<int, dimension> const& /*cell*/) {
            weights[i] = 0;
            for (std::size_t d = 0; d < dimension; ++d)
                deltas[d][i] = 0;
            for (std::size_t d = 0; d < 3; ++d)
                vs[d][i] = 0;
        };
    }

    // every chunk c moved whole, column by column, from slot from[c] to slot to[c], the columns
    //  slots_total long after: in place within the columns' capacity (no second copy of the
    //  particles), else into new columns (a growth reallocates anyway: one copy, not a regrow's
    //  then the moves)
    void copy_chunks_(chunk_offset_t const* const from, chunk_offset_t const* const to,
                      chunk_offset_t const* const sizes, std::size_t const cells,
                      std::size_t const slots_total)
    {
        auto static constexpr gpu = alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
        if (this->weight_.size() == 0)
        { // nothing to copy (an emptied array's first fill): the columns sized, capacity kept
            std::apply([&](auto&... c) { (c.resize(slots_total, false), ...); }, this->as_tuple());
            return;
        }
        if (slots_total > this->weight_.capacity())
            return copy_chunks_grown_(from, to, sizes, cells, slots_total);
        if constexpr (!gpu)
        { // in place: the layout keeps the chunks' order, so those moving down are copied first
          //  ascending, then those moving up descending: none lands on a slot not copied yet. The
          //  columns grown first (their values kept), cut to the new block after
            auto const each = [&](auto&& fn) {
                std::apply([&](auto&... c) { (fn(c), ...); }, this->as_tuple());
            };
            each([&](auto& c) { c.resize((std::max)(c.size(), slots_total), true); });
            for (std::size_t c = 0; c < cells; ++c)
                if (sizes[c] and to[c] < from[c])
                    each([&](auto& col) {
                        auto* const p = col.data();
                        std::copy(p + from[c], p + from[c] + sizes[c], p + to[c]);
                    });
            for (std::size_t c = cells; c-- > 0;)
                if (sizes[c] and to[c] > from[c])
                    each([&](auto& col) {
                        auto* const p = col.data();
                        std::copy_backward(p + from[c], p + from[c] + sizes[c],
                                           p + to[c] + sizes[c]);
                    });
            each([&](auto& c) { c.resize(slots_total, true); });
            return;
        }
        // the device, in place too: chains of chunks, each chunk's move reaching into the
        //  next's slots (its shift past the gap between them), a block a chain: its chunks moved
        //  in order (down ascending, up descending), each through the block's registers (loaded,
        //  the block synced, stored). Chains apart do not touch: they move in parallel
        if constexpr (gpu)
            DAMN_WITH_MKN_GPU(copy_chunks_on_device_(from, to, sizes, cells, slots_total));
    }

    // copy_chunks_ past the capacity: each chunk copied from the old columns into new ones (half
    //  as much again: appends grow a little each step), the old ones freed (after the device's
    //  copies: a free waits for the device)
    void copy_chunks_grown_(chunk_offset_t const* const from, chunk_offset_t const* const to,
                            chunk_offset_t const* const sizes, std::size_t const cells,
                            std::size_t const slots_total)
    {
        auto static constexpr gpu = alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
        std::decay_t<decltype(this->staged_)> grown;
        std::apply(
            [&](auto&... c) {
                (c.reserve(slots_total + slots_total / 2, false), ...);
                (c.resize(slots_total, false), ...);
            },
            grown.as_tuple());
        std::size_t constexpr static n_reals = 1 + dimension + 3; // weight, delta, v
        auto const columns                   = [](auto& v) {
            std::array<double*, n_reals> c{};
            c[0] = v.weight_.data();
            for (std::size_t d = 0; d < dimension; ++d)
                c[1 + d] = v.delta_[d].data();
            for (std::size_t d = 0; d < 3; ++d)
                c[1 + dimension + d] = v.v_[d].data();
            return c;
        };
        auto const src = columns(*this);
        auto const dst = columns(grown);
        if constexpr (gpu)
        { // the new pages placed on the device first (else the copy faults them in one by one),
          //  a block a chunk, its threads striding it
            DAMN_WITH_MKN_GPU({
                for (auto* const c : dst)
                    mkn::gpu::prefetch(c, slots_total);
                using Blocks = damn::core::gpu::BlockPerLauncher</*sync=*/false>;
                if (cells > 0)
                    Blocks{cells}([=] DAMN_ALL() {
                        auto const c = Blocks::block_idx();
                        for (std::size_t k = 0; k < n_reals; ++k)
                            for (std::size_t j = Blocks::thread_idx(); j < sizes[c];
                                 j += Blocks::threads())
                                dst[k][to[c] + j] = src[k][from[c] + j];
                    });
            });
        }
        else
            for (std::size_t c = 0; c < cells; ++c)
                for (std::size_t k = 0; k < n_reals; ++k)
                    std::copy(src[k] + from[c], src[k] + from[c] + sizes[c], dst[k] + to[c]);
        auto mine   = this->as_tuple();
        auto theirs = grown.as_tuple();
        mkn::kul::for_N<std::tuple_size_v<decltype(mine)>>(
            [&](auto c) { std::get<c>(mine).swap(std::get<c>(theirs)); });
    } // the old columns freed

    // a long chain's chunks [s, e), slots [lo, hi), moved in waves of a window of slots through
    //  the thread's scratch: every slot of the window loaded (its target noted), a kernel
    //  boundary, every one stored. Waves from the chain's leading end (up: its top first, down: its
    //  bottom), so a wave's targets only reach slots already loaded: those not yet loaded are all
    //  behind it
    template<std::size_t n_reals>
    void move_long_chain_(std::array<double*, n_reals> const& columns,
                          chunk_offset_t const* const from, chunk_offset_t const* const to,
                          chunk_offset_t const* const sizes, std::size_t const s,
                          std::size_t const e, std::size_t const lo, std::size_t const hi,
                          bool const up)
    {
        using Launcher = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
        auto static constexpr none          = std::numeric_limits<chunk_offset_t>::max();
        std::size_t constexpr static window = 1 << 16;
        damn::core::Scratch<double, alloc_mode> held_{n_reals * window};
        damn::core::Scratch<chunk_offset_t, alloc_mode> target_{window};
        auto* const held   = held_.data();
        auto* const target = target_.data();
        auto const wave    = [&](std::size_t const a, std::size_t const z) { // slots [a, z)
            auto const n = z - a;
            Launcher{n}([=] DAMN_ALL() {
                auto const u = damn::kernel::idx();
                if (u >= n)
                    return;
                auto const i  = a + u;
                std::size_t l = s, r = e; // the last chunk starting at or before i
                while (r - l > 1)
                    if (auto const m = (l + r) / 2; from[m] <= i)
                        l = m;
                    else
                        r = m;
                if (i >= std::size_t{from[l]} + sizes[l])
                {
                    target[u] = none; // a gap
                    return;
                }
                target[u] = static_cast<chunk_offset_t>(to[l] + (i - from[l]));
                for (std::size_t k = 0; k < n_reals; ++k)
                    held[k * window + u] = columns[k][i];
            });
            Launcher{n}([=] DAMN_ALL() {
                auto const u = damn::kernel::idx();
                if (u >= n or target[u] == none)
                    return;
                for (std::size_t k = 0; k < n_reals; ++k)
                    columns[k][target[u]] = held[k * window + u];
            });
        };
        if (up)
            for (std::size_t z = hi; z > lo; z = z > lo + window ? z - window : lo)
                wave(z > lo + window ? z - window : lo, z);
        else
            for (std::size_t a = lo; a < hi; a += window)
                wave(a, (std::min)(a + window, hi));
    }

    // copy_chunks_' device chains (chains_: each chunk's chain, each chain's first chunk, then
    //  per chain its first slot, its slots and its direction)
    void copy_chunks_on_device_(chunk_offset_t const* const from, chunk_offset_t const* const to,
                                chunk_offset_t const* const sizes, std::size_t const cells,
                                std::size_t const slots_total)
    {
        using Launcher   = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
        using Blocks     = damn::core::gpu::BlockPerLauncher</*sync=*/false>;
        auto const grown = (std::max)(this->weight_.size(), slots_total);
        std::apply([&](auto&... c) { damn::resize_columns(grown, true, c...); }, this->as_tuple());
        if (cells == 0)
            return;
        // the columns as plain pointers (a kernel captures trivially copyable data only): the
        //  doubles (weight, delta, v)
        std::size_t constexpr static n_reals = 1 + dimension + 3;
        std::array<double*, n_reals> columns{};
        columns[0] = this->weight_.data();
        for (std::size_t d = 0; d < dimension; ++d)
            columns[1 + d] = this->delta_[d].data();
        for (std::size_t d = 0; d < 3; ++d)
            columns[1 + dimension + d] = this->v_[d].data();
        // the columns' pages on the device first: written on the host (an initializer's appends)
        //  they would fault in one by one under the moves
        for (auto* const c : columns)
            mkn::gpu::prefetch(c, grown);

        this->chains_.resize(5 * cells + 1, /*copy=*/false);
        auto* const chain = this->chains_.data();
        auto* const first = chain + cells;
        auto* const info  = first + cells + 1; // per chain: its first slot, its slots, its way
        // chunk c starts a chain: what it covers (where it is, where it goes) all past what
        //  the chunk before covers. Empty chunks' starts keep the order: a move reaching over
        //  one reaches into it
        auto const starts_chain = [=] DAMN_ALL(std::size_t const c) {
            if (c == 0)
                return true;
            auto const before_end = (std::max)(from[c - 1], to[c - 1]) + sizes[c - 1];
            return before_end <= (std::min)(from[c], to[c]);
        };
        Launcher{cells}([=] DAMN_ALL() {
            if (auto const c = damn::kernel::idx(); c < cells)
                chain[c] = starts_chain(c);
        });
        auto const chains = mkn::gpu::exclusive_scan(chain, chain, cells);
        Launcher{cells + 1}([=] DAMN_ALL() {
            auto const c = damn::kernel::idx();
            if (c < cells and starts_chain(c))
                first[chain[c]] = static_cast<chunk_offset_t>(c);
            if (c == cells)
                first[chains] = static_cast<chunk_offset_t>(cells);
        });
        // each chain's slots from its first chunk's start to its last's end, and its direction
        //  (its chunks all move one way: 1 up, 2 down, 0 none)
        Launcher{chains}([=] DAMN_ALL() {
            if (auto const b = damn::kernel::idx(); b < chains)
            {
                auto const s = first[b], e = first[b + 1];
                info[3 * b]     = from[s];
                info[3 * b + 1] = from[e - 1] + sizes[e - 1] - from[s];
                info[3 * b + 2] = 0;
            }
        });
        Launcher{cells}([=] DAMN_ALL() {
            auto const c = damn::kernel::idx();
            if (c >= cells or sizes[c] == 0 or to[c] == from[c])
                return;
            auto const b    = starts_chain(c) ? chain[c] : chain[c] - 1;
            info[3 * b + 2] = to[c] > from[c] ? 1 : 2; // every writer the same
        });
        // chains past long_chain slots move in waves (a block a chain would take them alone)
        std::size_t constexpr static long_chain = 1 << 14;
        damn::core::Scratch<chunk_offset_t> spans{3 * std::size_t{chains}};
        damn::core::Scratch<chunk_offset_t> firsts{std::size_t{chains} + 1};
        mkn::gpu::take(info, spans.data(), spans.size());
        mkn::gpu::take(first, firsts.data(), firsts.size());
        Blocks{chains, /*threads=*/256}([=] DAMN_ALL() {
            std::uint32_t constexpr R = 4; // values a thread holds
            auto const t = Blocks::thread_idx(), T = Blocks::threads();
            auto const P = T * R; // a piece: what the block holds
            // [off, end) of chunk c, every column: loaded, synced, stored, synced
            auto const piece
                = [&](std::size_t const c, std::size_t const off, std::size_t const end) {
                      for (std::size_t k = 0; k < n_reals; ++k)
                      {
                          auto* const p = columns[k];
                          std::array<double, R> held{};
                          for (std::uint32_t r = 0; r < R; ++r)
                              if (auto const j = off + r * T + t; j < end)
                                  held[r] = p[from[c] + j];
                          __syncthreads();
                          for (std::uint32_t r = 0; r < R; ++r)
                              if (auto const j = off + r * T + t; j < end)
                                  p[to[c] + j] = held[r];
                          __syncthreads();
                      }
                  };
            auto const b = Blocks::block_idx();
            if (info[3 * b + 1] > long_chain)
                return; // in waves
            std::size_t const lo = first[b], hi = first[b + 1];
            for (std::size_t c = lo; c < hi; ++c) // down: ascending, each from its start
                if (to[c] < from[c])
                    for (std::size_t off = 0; off < sizes[c]; off += P)
                        piece(c, off, (std::min)(off + P, std::size_t{sizes[c]}));
            for (std::size_t c = hi; c-- > lo;) // up: descending, each from its end
                if (to[c] > from[c])
                    for (std::size_t end = sizes[c]; end > 0; end = end > P ? end - P : 0)
                        piece(c, end > P ? end - P : 0, end);
        });
        for (std::size_t b = 0; b < chains; ++b)
            if (spans[3 * b + 1] > long_chain and spans[3 * b + 2] != 0)
                move_long_chain_(columns, from, to, sizes, firsts[b], firsts[b + 1], spans[3 * b],
                                 spans[3 * b] + spans[3 * b + 1], spans[3 * b + 2] == 1);
        // cut to the block: within the capacity, nothing freed (the moves queued still see it)
        std::apply([&](auto&... c) { (c.resize(slots_total, true), ...); }, this->as_tuple());
    }
};


template<std::size_t dim, auto alloc_mode = damn::AllocatorMode::CPU>
using SoAChunkedVectorParticles = SoAChunkedParticles<SoAChunkedVector<dim, alloc_mode>>;


} // namespace plamn::core


#endif /* PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_SOA_HPP */
