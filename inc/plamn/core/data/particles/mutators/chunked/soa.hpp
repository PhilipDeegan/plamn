#ifndef PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_SOA_HPP
#define PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_SOA_HPP

// SoAChunked: SoA sorted by cell, with per cell chunks (mutators/chunked.hpp: the chunks'
//  bookkeeping), as AoSMapped is AoS + CellMap. The columns' part: slots moved and written column
//  by column, sort() scattering all columns into a second set of columns, swapped in

#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/data/particles/storage/soa.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/operators.hpp"

#include "mkn/gpu.hpp"
#include "mkn/kul/for.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>


namespace plamn::core
{

template<std::size_t dim>
using SoAChunks = Chunks<dim>;


template<std::size_t dim, auto alloc_mode_, auto _const_ = 0>
struct SoAChunkedSpan : public SoASpan<dim, alloc_mode_, _const_>
{
    using Super = SoASpan<dim, alloc_mode_, _const_>;
    using box_t = damn::core::Box<int, dim>;

    SoAChunkedSpan() = default;

    template<typename Particles_t>
    SoAChunkedSpan(Particles_t& particles)
        requires(!std::is_same_v<std::remove_const_t<Particles_t>, SoAChunkedSpan>) // not copies
        : Super{particles, 0, particles.size()}
        , box_{particles.box()}
        , starts_{particles.starts_data()}
        , sizes_{particles.sizes_data()}
        , sorted_{particles.sorted()}
    {
    }

    auto& box() const DAMN_ALL { return box_; }
    auto starts_data() const DAMN_ALL { return starts_; }
    auto sizes_data() const DAMN_ALL { return sizes_; }
    bool sorted() const DAMN_ALL { return sorted_; }

    box_t box_;
    chunk_offset_t const* starts_ = nullptr;
    chunk_offset_t const* sizes_  = nullptr;
    bool sorted_                  = false;
};


template<std::size_t dim, auto alloc_mode_>
struct SoAChunkedVector : public SoAVector<dim, alloc_mode_>,
                          public ChunkState<dim, SoAVector<dim, alloc_mode_>::template container_t>
{
    using Super  = SoAVector<dim, alloc_mode_>;
    using Chunks = ChunkState<dim, Super::template container_t>;
    using box_t  = damn::core::Box<int, dim>;

    template<typename T>
    using container_t = Super::template container_t<T>;

    SoAChunkedVector(box_t const& box = {}, std::size_t const size = 0)
        : Super(size)
        , Chunks{box}
    {
    }

    bool sorted() const { return this->sorted_ and this->sorted_size_ == this->size(); }

    Super scratch_; // the columns sort() scatters into, then swaps in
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

    using box_t = damn::core::Box<int, dimension>;
    using Ops::nbr_particles_in;
    using Super::size;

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

    template<typename Particle_t>
    void push_back(Particle_t const& particle)
        requires(storage_mode == StorageMode::VECTOR)
    {
        this->unsort();
        Super::push_back(particle);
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

    // that's particles appended, column by column: one bulk copy per column whatever that's
    //  allocator (e.g. a CPU staging array into GPU_UNIFIED). Unsorted until on_appended
    template<typename That>
    void append_columns(That const& that)
        requires(storage_mode == StorageMode::VECTOR)
    {
        this->unsort();
        std::size_t const offset = size();
        std::size_t const n      = that.size();
        if (n == 0)
            return;

        auto columns            = this->as_tuple();
        auto const that_columns = that.as_tuple();
        mkn::kul::for_N<std::tuple_size_v<decltype(columns)>>([&](auto c) {
            auto& column = std::get<c>(columns);
            column.resize(offset + n);
            damn::core::mem::copy<alloc_mode>(column.data() + offset,
                                              std::get<c>(that_columns).data(), n);
        });
    }

private:
    using Particle_t = Particle<dimension>;

    // ChunkedOps' storage hooks (mutators/chunked.hpp): the columns
    double weight_at_(std::size_t const i) const { return this->weight_[i]; }
    void set_weight_(std::size_t const i, double const w) { this->weight_[i] = w; }
    std::array<int, dimension> cell_at_(std::size_t const i) const
    {
        std::array<int, dimension> cell;
        for (std::size_t d = 0; d < dimension; ++d)
            cell[d] = this->iCell_[d][i];
        return cell;
    }

    void move_slot_(std::size_t const to, std::size_t const from)
    {
        auto columns = this->as_tuple();
        mkn::kul::for_N<std::tuple_size_v<decltype(columns)>>(
            [&](auto k) { std::get<k>(columns)[to] = std::get<k>(columns)[from]; });
    }

    void write_slot_(std::size_t const i, auto const& p)
    {
        this->weight_[i] = p.weight();
        mkn::kul::for_N<dimension>([&](auto d) {
            this->iCell_[d][i] = p.iCell()[d];
            this->delta_[d][i] = p.delta()[d];
        });
        mkn::kul::for_N<3>([&](auto d) { this->v_[d][i] = p.v()[d]; });
    }

    void write_filler_(std::size_t const i, std::array<int, dimension> const& cell)
    {
        this->weight_[i] = 0;
        mkn::kul::for_N<dimension>([&](auto d) {
            this->iCell_[d][i] = cell[d];
            this->delta_[d][i] = 0;
        });
        mkn::kul::for_N<3>([&](auto d) { this->v_[d][i] = 0; });
    }

    auto slot_weights_() const
    {
        auto const* weights = this->weight_.data();
        return [=] DAMN_ALL(std::size_t const i) { return weights[i]; };
    }
    auto slot_cells_() const
    {
        auto cells_of = mkn::kul::for_N<dimension, mkn::kul::for_N_R_mode::make_array>(
            [&](auto d) -> int const* { return this->iCell_[d].data(); });
        return [=] DAMN_ALL(std::size_t const i) {
            return mkn::kul::for_N<dimension, mkn::kul::for_N_R_mode::make_array>(
                [&](auto d) { return cells_of[d][i]; });
        };
    }

    // a kernel's write_filler_: slot i a gap of cell's chunk, through the columns' pointers (the
    //  current ones: taken after a scatter swapped its columns in)
    auto slot_fillers_()
    {
        std::array<int*, dimension> cells;
        std::array<double*, dimension> deltas;
        std::array<double*, 3> vs;
        for (std::size_t d = 0; d < dimension; ++d)
        {
            cells[d]  = this->iCell_[d].data();
            deltas[d] = this->delta_[d].data();
        }
        for (std::size_t d = 0; d < 3; ++d)
            vs[d] = this->v_[d].data();
        auto* const weights = this->weight_.data();
        return [=] DAMN_ALL(std::size_t const i, std::array<int, dimension> const& cell) {
            weights[i] = 0;
            for (std::size_t d = 0; d < dimension; ++d)
            {
                cells[d][i]  = cell[d];
                deltas[d][i] = 0;
            }
            for (std::size_t d = 0; d < 3; ++d)
                vs[d][i] = 0;
        };
    }

    // every column scattered into the scratch columns' slots to(i), swapped in
    void scatter_sorted_(auto const& to, std::size_t const n, std::size_t const slots_total)
    {
        auto static constexpr gpu = alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
        // the scratch columns with at least the live ones' capacity: swapped in, the sort keeps
        //  the headroom (the initializer's reserve, growth) instead of an exact fit
        auto const capacity = std::max(slots_total, this->weight_.capacity());
        auto const had      = this->scratch_.weight_.capacity();
        std::apply([&](auto&... c) { (c.reserve(capacity, false), ...); },
                   this->scratch_.as_tuple());
        if constexpr (gpu)
            if (this->scratch_.weight_.capacity() > had)
            { // whole on the device: the headroom's pages are first touched there (a later resize
              //  into them, e.g. the device sync's appends), not faulted in one by one
                DAMN_WITH_MKN_GPU(std::apply(
                    [](auto&... c) { (mkn::gpu::prefetch(c.data(), c.capacity()), ...); },
                    this->scratch_.as_tuple()));
            }
        this->scratch_.weight_.resize(slots_total, false);
        mkn::kul::for_N<dimension>([&](auto d) {
            this->scratch_.iCell_[d].resize(slots_total, false);
            this->scratch_.delta_[d].resize(slots_total, false);
        });
        mkn::kul::for_N<3>([&](auto d) { this->scratch_.v_[d].resize(slots_total, false); });
        // the columns as plain pointer arrays (a kernel captures trivially copyable data only):
        //  the doubles (weight, delta, v), the ints (iCell)
        std::size_t constexpr static n_reals = 1 + dimension + 3;
        struct Columns
        {
            std::array<double*, n_reals> reals;
            std::array<int*, dimension> cells;
        };
        auto const columns = [](auto& v) {
            Columns c{};
            c.reals[0] = v.weight_.data();
            for (std::size_t d = 0; d < dimension; ++d)
            {
                c.reals[1 + d] = v.delta_[d].data();
                c.cells[d]     = v.iCell_[d].data();
            }
            for (std::size_t d = 0; d < 3; ++d)
                c.reals[1 + dimension + d] = v.v_[d].data();
            return c;
        };
        auto const src     = columns(*this);
        auto const dst     = columns(this->scratch_);
        auto const scatter = [=] DAMN_ALL(std::size_t const i) {
            auto const slot = to(i);
            if (slot == std::numeric_limits<std::size_t>::max())
                return;
            for (std::size_t c = 0; c < n_reals; ++c)
                dst.reals[c][slot] = src.reals[c][i];
            for (std::size_t c = 0; c < dimension; ++c)
                dst.cells[c][slot] = src.cells[c][i];
        };
        if constexpr (gpu)
        { // queued on the default stream: the caller (sort) syncs
            DAMN_WITH_MKN_GPU(
                damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>{n}([=] DAMN_ALL() {
                    if (auto const i = damn::kernel::idx(); i < n)
                        scatter(i);
                }));
        }
        else
            for (std::size_t i = 0; i < n; ++i)
                scatter(i);

        auto mine   = this->as_tuple();
        auto theirs = this->scratch_.as_tuple();
        mkn::kul::for_N<std::tuple_size_v<decltype(mine)>>(
            [&](auto c) { std::get<c>(mine).swap(std::get<c>(theirs)); });
    }
};


template<std::size_t dim, auto alloc_mode = damn::AllocatorMode::CPU>
using SoAChunkedVectorParticles = SoAChunkedParticles<SoAChunkedVector<dim, alloc_mode>>;


} // namespace plamn::core


#endif /* PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_SOA_HPP */
