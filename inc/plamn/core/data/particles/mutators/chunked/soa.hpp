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

#include "mkn/gpu.hpp"
#include "mkn/kul/for.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>


namespace plamn::core
{

template<std::size_t dim>
using SoAChunks = Chunks<dim>;


template<std::size_t dim, auto alloc_mode_, auto _const_ = 0>
struct SoAChunkedSpan : public SoASpan<dim, alloc_mode_, _const_, /*cells=*/false>
{
    using Super = SoASpan<dim, alloc_mode_, _const_, /*cells=*/false>;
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


template<std::size_t dim, auto alloc_mode_>
struct SoAChunkedVector
    : public SoAVector<dim, alloc_mode_, /*cells=*/false>,
      public ChunkState<dim, SoAVector<dim, alloc_mode_, /*cells=*/false>::template container_t,
                        alloc_mode_>
{
    using Super  = SoAVector<dim, alloc_mode_, /*cells=*/false>;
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

    Super scratch_; // the columns sort() scatters into, swaps in, then frees
    Super staged_;  // the device sync's movers, out of their slots until placed (a lay out
                    //  in between swaps scratch_); damn's device items arriving
    std::array<container_t<int>, dim> incoming_cells_; // those items' cells (no iCell column)
    std::size_t incoming_ = 0;                         // those items, placed by items_appended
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

    // every chunk c copied whole, column by column, from slot from[c] to slot to[c] of the
    //  scratch columns (slots_total of them), swapped in; the old columns freed (kept, every
    //  array laid out once would hold its particles twice: a tile set, all of them)
    void copy_chunks_(chunk_offset_t const* const from, chunk_offset_t const* const to,
                      chunk_offset_t const* const sizes, std::size_t const cells,
                      std::size_t const slots_total)
    {
        auto static constexpr gpu = alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
        if (this->weight_.size() == 0)
        { // nothing to copy (an emptied array's first fill): its own columns sized, their
          //  capacity kept
            std::apply([&](auto&... c) { (c.resize(slots_total, false), ...); }, this->as_tuple());
            return;
        }
        if constexpr (!gpu)
            if (static bool const in_place = std::getenv("PLAMN_INPLACE"); in_place)
            { // PROTOTYPE: in place, no scratch: the layout keeps the chunks' order, so those
              // moving
              //  down go first ascending, then those moving up descending: none lands on a source
              //  not yet copied. The columns grown first (their values kept), shrunk after
                auto const n = (std::max)(this->weight_.size(), slots_total);
                std::apply([&](auto&... col) { (col.resize(n, true), ...); }, this->as_tuple());
                auto const each = [&](auto&& fn) {
                    std::apply([&](auto&... col) { (fn(col.data()), ...); }, this->as_tuple());
                };
                for (std::size_t c = 0; c < cells; ++c)
                    if (sizes[c] and to[c] < from[c])
                        each([&](auto* p) {
                            std::copy(p + from[c], p + from[c] + sizes[c], p + to[c]);
                        });
                for (std::size_t c = cells; c-- > 0;)
                    if (sizes[c] and to[c] > from[c])
                        each([&](auto* p) {
                            std::copy_backward(p + from[c], p + from[c] + sizes[c],
                                               p + to[c] + sizes[c]);
                        });
                std::apply([&](auto&... col) { (col.resize(slots_total, true), ...); },
                           this->as_tuple());
                return;
            }
        // the scratch columns with at least the live ones' capacity: swapped in, the sort keeps
        //  the headroom (the initializer's reserve, growth) instead of an exact fit
        auto const capacity = std::max(slots_total, this->weight_.capacity());
        std::apply([&](auto&... c) { (c.reserve(capacity, false), ...); },
                   this->scratch_.as_tuple());
        if constexpr (gpu)
            if (slots_total > 0)
            { // every sort: the scratch is the last live columns, which appends grew without a
              //  prefetch; else the scatter faults their pages in one by one
                DAMN_WITH_MKN_GPU(std::apply(
                    [&](auto&... c) { (mkn::gpu::prefetch(c.data(), slots_total), ...); },
                    this->scratch_.as_tuple()));
            }
        this->scratch_.weight_.resize(slots_total, false);
        mkn::kul::for_N<dimension>(
            [&](auto d) { this->scratch_.delta_[d].resize(slots_total, false); });
        mkn::kul::for_N<3>([&](auto d) { this->scratch_.v_[d].resize(slots_total, false); });
        // the columns as plain pointer arrays (a kernel captures trivially copyable data only):
        //  the doubles (weight, delta, v)
        std::size_t constexpr static n_reals = 1 + dimension + 3;
        struct Columns
        {
            std::array<double*, n_reals> reals;
        };
        auto const columns = [](auto& v) {
            Columns c{};
            c.reals[0] = v.weight_.data();
            for (std::size_t d = 0; d < dimension; ++d)
                c.reals[1 + d] = v.delta_[d].data();
            for (std::size_t d = 0; d < 3; ++d)
                c.reals[1 + dimension + d] = v.v_[d].data();
            return c;
        };
        auto const src  = columns(*this);
        auto const dst  = columns(this->scratch_);
        auto const copy = [=](std::size_t const c) {
            for (std::size_t k = 0; k < n_reals; ++k)
                for (std::size_t j = 0; j < sizes[c]; ++j)
                    dst.reals[k][to[c] + j] = src.reals[k][from[c] + j];
        };
        if constexpr (gpu)
        { // a block per chunk, its threads striding the chunk; queued on the default stream: the
          //  caller (sort) syncs
            DAMN_WITH_MKN_GPU({
                using Launcher = damn::core::gpu::BlockPerLauncher</*sync=*/false>;
                if (cells > 0)
                    Launcher{cells}([=] DAMN_ALL() {
                        auto const c = Launcher::block_idx();
                        for (std::size_t k = 0; k < n_reals; ++k)
                            for (std::size_t j = Launcher::thread_idx(); j < sizes[c];
                                 j += Launcher::threads())
                                dst.reals[k][to[c] + j] = src.reals[k][from[c] + j];
                    });
            });
        }
        else
            for (std::size_t c = 0; c < cells; ++c)
                copy(c);

        auto mine   = this->as_tuple();
        auto theirs = this->scratch_.as_tuple();
        mkn::kul::for_N<std::tuple_size_v<decltype(mine)>>(
            [&](auto c) { std::get<c>(mine).swap(std::get<c>(theirs)); });
        this->scratch_.free();
    }
};


template<std::size_t dim, auto alloc_mode = damn::AllocatorMode::CPU>
using SoAChunkedVectorParticles = SoAChunkedParticles<SoAChunkedVector<dim, alloc_mode>>;


} // namespace plamn::core


#endif /* PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_SOA_HPP */
