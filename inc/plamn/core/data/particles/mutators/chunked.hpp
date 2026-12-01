#ifndef PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_HPP
#define PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_HPP

// particles in per cell chunks: doc/core/data/particles/mutators/chunked.md
// stale (sorted() false) after any change but resettle / insert / remove, until sort();
//  GPU_UNIFIED sorts: the order within a cell is not deterministic

#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/def.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/operators.hpp"
#include "damn/core/operators.hpp"

#include "mkn/gpu.hpp"
#include "mkn/gpu/scan.hpp"
#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core
{

// per cell offsets type: particles per patch fit in 32 bits, and device atomics on it are cheap
using chunk_offset_t = std::uint32_t;


// the chunks view shared by the vector and the span: shell box + starts and sizes pointers
template<std::size_t dim>
struct Chunks
{
    using box_t = damn::core::Box<int, dim>;

    // flat C order index of cell (x[, y[, z]]) in shell
    static std::size_t flat(box_t const& shell, auto const& cell) DAMN_ALL
    {
        std::size_t idx = 0;
        for (std::size_t d = 0; d < dim; ++d)
            idx = idx * (shell.upper[d] - shell.lower[d] + 1) + (cell[d] - shell.lower[d]);
        return idx;
    }

    // the cell of flat index c in shell
    static std::array<int, dim> cell(box_t const& shell, std::size_t c) DAMN_ALL
    {
        std::array<int, dim> cell;
        for (std::size_t d = dim; d-- > 0;)
        {
            auto const e = static_cast<std::size_t>(shell.upper[d] - shell.lower[d] + 1);
            cell[d]      = shell.lower[d] + static_cast<int>(c % e);
            c /= e;
        }
        return cell;
    }

    // the chunk slot i is in: the last whose key is at or before it (keys: the chunks' starts, an
    //  empty chunk's the next non empty one's: they never decrease)
    static std::size_t chunk_of(chunk_offset_t const* starts, std::size_t const cells,
                                std::size_t const i) DAMN_ALL
    {
        std::size_t lo = 0, hi = cells;
        while (hi - lo > 1)
        {
            auto const mid = lo + (hi - lo) / 2;
            if (starts[mid] <= i)
                lo = mid;
            else
                hi = mid;
        }
        return lo;
    }

    // calls fn(start, size) per contiguous particle range of the cells of box (clipped to
    //  shell), adjacent ranges merged (no gap between them), empty ones skipped
    static void for_each_range(box_t const& shell, chunk_offset_t const* starts,
                               chunk_offset_t const* sizes, box_t const& box, auto&& fn)
    {
        auto const clipped = box * shell;
        if (!clipped)
            return;

        std::size_t start = 0, size = 0;
        damn::core::for_each_span(*clipped,
                                  [&](auto const& span_start, std::uint32_t const span_size) {
                                      auto const c0 = flat(shell, span_start);
                                      for (std::size_t c = c0; c < c0 + span_size; ++c)
                                      {
                                          std::size_t const s = starts[c], n = sizes[c];
                                          if (n == 0)
                                              continue;
                                          if (size > 0 and start + size == s)
                                              size += n;
                                          else
                                          {
                                              if (size > 0)
                                                  fn(start, size);
                                              start = s;
                                              size  = n;
                                          }
                                      }
                                  });
        if (size > 0)
            fn(start, size);
    }
};


// a slot's move in its push, for the sync after it (kept in the array's slots_ until then): 0 the
//  same cell, else 1 + its shifts (-1, 0, 1, each + 1) as base 3 digits, or far: more than a cell
//  in some direction (the sync then sorts)
struct ChunkMove
{
    chunk_offset_t constexpr static far = std::numeric_limits<chunk_offset_t>::max();

    template<std::size_t dim>
    static chunk_offset_t code(auto const& from, auto const& to) DAMN_ALL
    {
        chunk_offset_t c = 0, place = 1;
        bool moved = false;
        for (std::size_t d = 0; d < dim; ++d)
        {
            int const shift = to[d] - from[d];
            if (shift < -1 or shift > 1)
                return far;
            moved = moved or shift != 0;
            c += static_cast<chunk_offset_t>(shift + 1) * place;
            place *= 3;
        }
        return moved ? c + 1 : 0;
    }

    // cell (the slot's cell now) back to the cell it left, for a code neither 0 nor far
    template<std::size_t dim>
    static void origin(auto& cell, chunk_offset_t code) DAMN_ALL
    {
        code -= 1;
        for (std::size_t d = 0; d < dim; ++d)
        {
            cell[d] -= static_cast<int>(code % 3) - 1;
            code /= 3;
        }
    }
};


// what a chunked vector holds beside its particles (container_t: its allocator's vector)
template<std::size_t dim, template<typename> typename container_t>
struct ChunkState
{
    using box_t = damn::core::Box<int, dim>;

    ChunkState(box_t const& box = {})
        : box_{box}
    {
    }

    auto& box() const { return box_; }
    auto starts_data() const { return starts_.data(); }
    auto sizes_data() const { return sizes_.data(); }

    // the chunks are stale after any change to the particles but resettle / insert / remove,
    //  until the next sort()
    void unsort() { sorted_ = false; }

    // gaps between the chunks (set_slack): 0, none, a sort on every change of cell
    MKN_KUL_FN_SIG_RET bool has_slack() const { return slack_ > 0; }

    // sort()'s gaps: the arrival room (over_alloc, a fraction of the particles of domain's border
    //  cells: particles_def.hpp) spread over domain's cells (the patch's: box() is the cell
    //  map's, larger), its border cells weighted border to 1 inside
    void set_slack(double const fraction, box_t const& domain, double const border = 3)
    {
        slack_         = fraction;
        slack_domain_  = domain;
        border_weight_ = border;
    }

    box_t box_;
    container_t<chunk_offset_t> starts_; // per cell
    container_t<chunk_offset_t> sizes_;  // per cell
    container_t<chunk_offset_t> gaps_;   // per cell, after its chunk, sort() scratch; on the
                                         //  device each chunk's capacity (particles + gap)
    container_t<chunk_offset_t> slots_;  // per particle slot in its cell, sort() scratch; the
                                         //  device sync's fates before it
    container_t<chunk_offset_t> counts_; // the device sync's counters (kept: no allocation)
    container_t<chunk_offset_t> movers_; // the device resettle's slots of movers / leavers
    container_t<chunk_offset_t> dirty_;  // per cell: the device resettle compacts its chunk
    container_t<double> cell_weights_;   // per cell, the device sort's gap weights' running total
    double slack_            = 0;
    box_t slack_domain_      = {};
    double border_weight_    = 3;
    bool sorted_             = false;
    std::size_t sorted_size_ = 0;
    // the host resettle's particles changing chunk (add_crosser): their slot, the chunk they left,
    //  the cell they entered (layouts without cells in their slots). With the owned state, not in
    //  ChunkedOps (spans stay plain data, device copyable)
    struct Crosser
    {
        std::size_t slot, from;
        std::array<int, dim> to;
    };
    std::vector<Crosser> crossers_;
    bool crossers_valid_ = false;
    // particles whole (with their cell) until sort() places them: appended where their chunk had
    //  no room, or moved out of their chunk
    std::vector<Particle<dim>> pending_;
    container_t<chunk_offset_t> old_starts_; // per cell, sort()'s copy of the starts it reads
};


template<typename Derived, std::size_t dim, auto alloc_mode>
class ChunkedOps
{
public:
    using box_t      = damn::core::Box<int, dim>;
    using Particle_t = Particle<dim>;

    // the cells the chunks cover
    auto shell() const { return damn::core::grow(self().box(), 1); }

    // particles of cell, as {start, size}
    auto cell_range(auto const& cell) const
    {
        DAMN_ASSERT(self().sorted());
        auto const c = Chunks<dim>::flat(shell(), cell);
        return std::pair<std::size_t, std::size_t>{self().starts_[c], self().sizes_[c]};
    }

    // fn(start, size) per contiguous range of the particles in box
    void for_each_range(box_t const& box, auto&& fn) const
    {
        DAMN_ASSERT(self().sorted());
        Chunks<dim>::for_each_range(shell(), self().starts_data(), self().sizes_data(), box, fn);
    }

    // fn(cell, start, size) per cell holding particles, its particles only (not its gaps)
    void for_each_cell(auto&& fn) const
    {
        DAMN_ASSERT(self().sorted());
        std::size_t const cells = shell().size();
        for (std::size_t c = 0; c < cells; ++c)
            if (auto const n = self().sizes_[c]; n > 0)
                fn(cell_of_(c), static_cast<std::size_t>(self().starts_[c]),
                   static_cast<std::size_t>(n));
    }

    // the particles, not the gaps (sorted)
    MKN_KUL_FN_SIG_RET std::size_t nbr_particles() const
    {
        std::size_t n = 0;
        for_each_range(shell(), [&](auto, auto const size) { n += size; });
        return n;
    }

    std::size_t count(box_t const& box) const
    {
        std::size_t n = 0;
        for_each_range(box, [&](auto, auto const size) { n += size; });
        return n;
    }

    std::size_t nbr_particles_in(box_t const& box) const { return count(box); }
    std::size_t nbr_particles_in(std::array<int, dim> const& cell) const
    {
        return cell_range(cell).second;
    }

    // a particle into cell's chunk, its tail or head gap, whichever is larger: false if neither
    //  has room (or cell is outside the shell, or the array was appended to since its sort)
    bool insert(auto const& particle);

    // the particle of slot i, in the chunk of cell c (flat), out: the end of the chunk with the
    //  smaller gap next to it fills the hole, so the gaps either side even out
    void remove(std::size_t c, std::size_t i);

    // after particles' cells changed (a push): each chunk's particles no longer in its cell taken
    //  out; those keep(cell) (or in the box keep) inserted into their new chunk (else a full sort,
    //  they appended), the others given to leave(particle). Returns whether it sorted
    bool resettle(auto const& keep, auto&& leave);

    // counting sort by cell over shell(), the particles moved whole, chunks laid out with the
    //  slack's gaps between them (weight 0 slots, dropped: gaps)
    void sort();

    // every chunk empty and the array sorted, without a sort: an emptied array's (clear)
    void empty_chunks();

    // sorted without gaps: the particles only, in cell order (e.g. to be written out); sort()
    //  lays the gaps out again
    void compact()
    {
        auto const slack = self().slack_;
        self().slack_    = 0;
        sort();
        self().slack_ = slack;
    }

    // the push's record of the particles that changed cell (their slot, the chunk of the cell
    //  they left): resettle() then takes them instead of scanning every chunk. Only a push of a
    //  sorted array records (every particle that crossed), sort() drops it, resettle() uses it up
    void begin_crossers()
    {
        self().crossers_.clear();
        self().crossers_valid_ = self().sorted();
    }
    void add_crosser(std::size_t const slot, auto const& from)
    {
        self().crossers_.push_back({slot, Chunks<dim>::flat(shell(), from), {}});
    }
    // and the cell it entered: layouts whose slots do not hold their cell
    void add_crosser(std::size_t const slot, auto const& from, auto const& to)
    {
        std::array<int, dim> cell;
        for (std::size_t d = 0; d < dim; ++d)
            cell[d] = to[d];
        self().crossers_.push_back({slot, Chunks<dim>::flat(shell(), from), cell});
    }

    // the particles, sorted or not: the chunks' and the pending ones (not the gaps)
    MKN_KUL_FN_SIG_RET std::size_t count_all() const
    {
        std::size_t n           = 0;
        std::size_t const cells = chunk_count_();
        for (std::size_t c = 0; c < cells; ++c)
            n += self().sizes_[c];
        if constexpr (requires { self().pending_; })
            n += self().pending_.size();
        return n;
    }

    // fn(particle) per particle, whole: the chunks' (each slot its chunk's cell), then the pending
    //  ones. Not between a push and its sync (the crossers' cells are not the chunks')
    void for_each_particle(auto&& fn) const
    {
        if constexpr (requires { self().pending_; })
            DAMN_ASSERT(!self().crossers_valid_ or self().crossers_.empty());
        std::size_t const cells = chunk_count_();
        for (std::size_t c = 0; c < cells; ++c)
        {
            auto const cell = cell_of_(c);
            for (std::size_t i = self().starts_[c]; i < self().starts_[c] + self().sizes_[c]; ++i)
                if constexpr (Derived::cells_in_slots)
                    fn(self().copy(i));
                else
                    fn(self().copy(i, cell));
        }
        if constexpr (requires { self().pending_; }) // a span's array is sorted, or not viewed
            for (auto const& p : self().pending_)
                fn(p);
    }

    // every particle out, whole (the push's crossers with the cell they entered), the array
    //  emptied: a small array (level ghosts) sorted out again by its caller
    void drain(std::vector<Particle_t>& out);

    // a gap slot of chunk c (flat): weight 0, the chunk's cell
    void filler_(std::size_t const i, std::size_t const c) { self().write_filler_(i, cell_of_(c)); }

    // the chunks there are: none before an array's first sort
    std::size_t chunk_count_() const
    {
        if constexpr (requires { self().sizes_.size(); })
            return self().sizes_.size();
        else
            return self().cells_;
    }

    // particle kept whole until the next sort places it
    void pend_(auto const& particle)
    {
        self().pending_.push_back(Particle_t{particle});
        self().unsort();
    }

protected:
    auto& self() { return static_cast<Derived&>(*this); }
    auto& self() const { return static_cast<Derived const&>(*this); }


    // take the recorded crossers out of their chunks: their slots filled from the chunks' tails
    //  (each chunk's crossers are consecutive and ascending: one pass per chunk)
    void take_crossers_(std::vector<Particle_t>& moved);

    // the cell of flat index c in the shell
    std::array<int, dim> cell_of_(std::size_t c) const
    {
        auto const shell = this->shell();
        std::array<int, dim> cell;
        for (std::size_t d = dim; d-- > 0;)
        {
            auto const n = static_cast<std::size_t>(shell.upper[d] - shell.lower[d] + 1);
            cell[d]      = shell.lower[d] + static_cast<int>(c % n);
            c /= n;
        }
        return cell;
    }

    // the end of the last non empty chunk before c, the start of the first after c
    MKN_KUL_FN_SIG_RET std::size_t prev_end_(std::size_t const c) const
    {
        for (std::size_t k = c; k-- > 0;)
            if (self().sizes_[k])
                return self().starts_[k] + self().sizes_[k];
        return 0;
    }
    MKN_KUL_FN_SIG_RET std::size_t next_start_(std::size_t const c) const
    {
        for (std::size_t k = c + 1; k < self().sizes_.size(); ++k)
            if (self().sizes_[k])
                return self().starts_[k];
        return self().size();
    }

    // chunks a slide may cascade through (each moves one particle), before a full sort
    static constexpr std::size_t max_slides = 8;

    // the next non empty chunk after c moved up one slot into its tail gap, making that gap first
    //  by sliding the chunk after it (and so on, up to depth chunks): a free slot after c
    bool slide_next_(std::size_t const c, std::size_t const depth = max_slides)
    {
        for (std::size_t k = c + 1; k < self().sizes_.size(); ++k)
            if (self().sizes_[k])
            {
                auto& start = self().starts_[k];
                auto& n     = self().sizes_[k];
                if (next_start_(k) == start + n and (depth == 1 or !slide_next_(k, depth - 1)))
                    return false;
                self().move_slot_(start + n, start);
                filler_(start, c);
                ++start;
                return true;
            }
        return false;
    }
    // the previous non empty chunk before c moved down one slot into its head gap, the same way
    bool slide_prev_(std::size_t const c, std::size_t const depth = max_slides)
    {
        for (std::size_t k = c; k-- > 0;)
            if (self().sizes_[k])
            {
                auto& start = self().starts_[k];
                auto& n     = self().sizes_[k];
                if (prev_end_(k) == start and (depth == 1 or !slide_prev_(k, depth - 1)))
                    return false;
                self().move_slot_(start - 1, start + n - 1);
                filler_(start + n - 1, k);
                --start;
                return true;
            }
        return false;
    }
};


template<typename Derived, std::size_t dim, auto alloc_mode>
bool ChunkedOps<Derived, dim, alloc_mode>::insert(auto const& particle)
{
    if (!self().sorted()) // appended to since: the chunks no longer bound the particles
        return false;
    auto const shell = this->shell();
    damn::core::Point<int, dim> cell;
    for (std::size_t d = 0; d < dim; ++d)
        cell[d] = particle.iCell()[d];
    if (!isIn(cell, shell))
        return false;
    auto const c     = Chunks<dim>::flat(shell, cell);
    auto& start      = self().starts_[c];
    auto& n          = self().sizes_[c];
    auto const lower = prev_end_(c);
    auto const upper = next_start_(c);
    if (n == 0)
    { // the middle of the gap it is in
        if (upper == lower)
            return false;
        start = static_cast<chunk_offset_t>(lower + (upper - lower) / 2);
        self().write_slot_(start, particle);
        n = 1;
        return true;
    }
    std::size_t head = start - lower, tail = upper - (start + n);
    if (head == 0 and tail == 0)
    { // a neighbour chunk slides over by one into its other gap: its first particle to its tail
      //  (the next chunk), or its last to its head (the previous one)
        if (slide_next_(c))
            tail = 1;
        else if (slide_prev_(c))
            head = 1;
        else
            return false;
    }
    if (tail >= head)
        self().write_slot_(start + n, particle);
    else
        self().write_slot_(--start, particle);
    ++n;
    return true;
}

template<typename Derived, std::size_t dim, auto alloc_mode>
void ChunkedOps<Derived, dim, alloc_mode>::remove(std::size_t const c, std::size_t const i)
{
    auto& start = self().starts_[c];
    auto& n     = self().sizes_[c];
    DAMN_ASSERT(n > 0 and i >= start and i < start + n);
    std::size_t const head = start - prev_end_(c), tail = next_start_(c) - (start + n);
    if (tail <= head)
    { // the last fills the hole, the tail gap grows
        auto const last = start + n - 1;
        if (i != last)
            self().move_slot_(i, last);
        filler_(last, c);
    }
    else
    { // the first fills it, the head gap grows
        if (i != start)
            self().move_slot_(i, start);
        filler_(start, c);
        ++start;
    }
    --n;
}

template<typename Derived, std::size_t dim, auto alloc_mode>
void ChunkedOps<Derived, dim, alloc_mode>::take_crossers_(std::vector<Particle_t>& moved)
{
    DAMN_LOG_SCOPE(3, "SoAChunked::take_crossers");
    self().crossers_valid_ = false;
    moved.reserve(self().crossers_.size());
    for (auto const& x : self().crossers_)
    {
        if constexpr (Derived::cells_in_slots)
            moved.push_back(self().copy(x.slot));
        else
            moved.push_back(self().copy(x.slot, x.to));
        self().set_weight_(x.slot, 0); // a hole until filled
    }
    for (std::size_t k = 0; k < self().crossers_.size();)
    {
        auto const c = self().crossers_[k].from;
        auto& n      = self().sizes_[c];
        auto end     = static_cast<std::size_t>(self().starts_[c]) + n;
        for (; k < self().crossers_.size() and self().crossers_[k].from == c; ++k)
        {
            auto const hole = self().crossers_[k].slot;
            while (end > hole and self().weight_at_(end - 1) == 0) // holes at the tail: gap
                filler_(--end, c);
            if (end <= hole)
                continue; // trimmed off with the tail
            self().move_slot_(hole, end - 1);
            filler_(--end, c);
        }
        n = static_cast<std::remove_reference_t<decltype(n)>>(end - self().starts_[c]);
    }
    self().crossers_.clear();
}


template<typename Derived, std::size_t dim, auto alloc_mode>
bool ChunkedOps<Derived, dim, alloc_mode>::resettle(auto const& keep, auto&& leave)
{
    auto const kept = [&](auto const& cell) {
        if constexpr (std::is_same_v<std::decay_t<decltype(keep)>, box_t>)
            return isIn(damn::core::Point<int, dim>{cell}, keep);
        else
            return keep(cell);
    };
    DAMN_LOG_SCOPE(2, "SoAChunked::resettle");
    DAMN_ASSERT(self().sorted());
    // the thread's (patches resettle concurrently): moved, then overflow, used up here
    static thread_local std::vector<Particle_t> moved;    // the particles that changed cell
    static thread_local std::vector<Particle_t> overflow; // no room in their chunk
    moved.clear();
    overflow.clear();
    if (self().crossers_valid_)
        take_crossers_(moved);
    else if constexpr (!Derived::cells_in_slots)
        DAMN_ASSERT(false); // only the push's record says which particles moved
    else
        for (std::size_t c = 0; c < self().sizes_.size(); ++c)
        {
            auto const cell = cell_of_(c);
            for (std::size_t i = self().starts_[c]; i < self().starts_[c] + self().sizes_[c];)
            {
                if (self().cell_at_(i) == cell)
                {
                    ++i;
                    continue;
                }
                moved.push_back(self().copy(i));
                remove(c, i); // slot i holds another particle of the chunk now, or is its head gap
                if (i < self().starts_[c])
                    i = self().starts_[c];
            }
        }
    for (auto const& p : moved)
    {
        if (!kept(p.iCell()))
            leave(p);
        else if (!insert(p))
            overflow.push_back(p);
    }
    if (overflow.empty())
        return false;
    for (auto const& p : overflow)
        self().push_back(p);
    sort();
    return true;
}


template<typename Derived, std::size_t dim, auto alloc_mode>
void ChunkedOps<Derived, dim, alloc_mode>::empty_chunks()
{
    auto& s                 = self();
    std::size_t const cells = this->shell().size();
    s.starts_.resize(cells, /*copy=*/false);
    s.sizes_.resize(cells, /*copy=*/false);
    auto* const starts = s.starts_.data();
    auto* const sizes  = s.sizes_.data();
    if constexpr (alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
    {
        DAMN_WITH_MKN_GPU({
            using Launcher = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/true>;
            Launcher{cells}([=] DAMN_ALL() {
                if (auto const c = damn::kernel::idx(); c < cells)
                    starts[c] = sizes[c] = 0;
            });
        });
    }
    else
    {
        std::fill(starts, starts + cells, chunk_offset_t{0});
        std::fill(sizes, sizes + cells, chunk_offset_t{0});
    }
    s.crossers_valid_ = false;
    s.sorted_         = true;
    s.sorted_size_    = 0;
}


template<typename Derived, std::size_t dim, auto alloc_mode>
void ChunkedOps<Derived, dim, alloc_mode>::drain(std::vector<Particle_t>& out)
{
    out.clear();
    if (self().crossers_valid_)
        take_crossers_(out);
    for (std::size_t c = 0; c < self().sizes_.size(); ++c)
    {
        auto const cell = cell_of_(c);
        for (std::size_t i = self().starts_[c]; i < self().starts_[c] + self().sizes_[c]; ++i)
            if constexpr (Derived::cells_in_slots)
                out.push_back(self().copy(i));
            else
                out.push_back(self().copy(i, cell));
    }
    out.insert(out.end(), self().pending_.begin(), self().pending_.end());
    self().clear();
}


template<typename Derived, std::size_t dim, auto alloc_mode>
void ChunkedOps<Derived, dim, alloc_mode>::sort()
{
    DAMN_LOG_SCOPE(2, "SoAChunked::sort");
    self().crossers_valid_     = false; // the slots change
    auto static constexpr gpu  = alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
    using Op                   = damn::core::Operators<chunk_offset_t, /*atomic=*/gpu, /*GPU=*/gpu>;
    auto static constexpr none = std::numeric_limits<chunk_offset_t>::max(); // a gap's slot

    auto& s                 = self();
    auto const shell        = this->shell();
    std::size_t const n     = s.size();
    std::size_t const cells = shell.size();

    if constexpr (!Derived::cells_in_slots)
    { // the push's crossers whole into pending; the live slots are then all in their own cell's
      //  chunk, which the starts as they were tell (old_starts_: the count rewrites the starts)
        if (!s.crossers_.empty())
        {
            static thread_local std::vector<Particle_t> moved;
            moved.clear();
            take_crossers_(moved);
            s.pending_.insert(s.pending_.end(), moved.begin(), moved.end());
        }
        DAMN_ASSERT(n == 0 or s.starts_.size() == cells);
        // an empty chunk's start can lie past the next chunk's (it grew head first): it takes the
        //  next non empty chunk's start, the keys then never decrease (todo: on the device)
        auto const old_cells = s.starts_.size();
        s.old_starts_.resize(old_cells, /*copy=*/false);
        auto* const keys = s.old_starts_.data();
        std::size_t next = n;
        for (std::size_t c = old_cells; c-- > 0;)
            next = keys[c] = s.sizes_[c] ? s.starts_[c] : static_cast<chunk_offset_t>(next);
    }

    s.starts_.resize(cells, /*copy=*/false);
    s.sizes_.resize(cells, /*copy=*/false);
    s.gaps_.resize(cells, /*copy=*/false);
    s.slots_.resize(n, /*copy=*/false);

    auto* const sizes   = s.sizes_.data();
    auto* const slots   = s.slots_.data();
    auto const weights  = s.slot_weights_();
    auto const cells_of = s.slot_cells_();
    auto const cell_idx = [=] DAMN_ALL(std::size_t const i) {
        auto const cell = cells_of(i);
        DAMN_ASSERT(isIn(damn::core::Point{cell}, shell));
        return Chunks<dim>::flat(shell, cell);
    };

    // 1. each particle's slot in its cell, the cells' sizes (gaps: weight 0, dropped)
    auto const count = [=] DAMN_ALL(std::size_t const i) {
        slots[i] = weights(i) == 0 ? none : Op{sizes[cell_idx(i)]}.increment_return_old();
    };
    auto* const starts = s.starts_.data();
    if constexpr (gpu)
    { // on the device: kernels queued on the default stream, the scan's total back on the host
      //  (its one wait), the scatter, the gaps' fillers, a sync: sort() returns the array ready
      //  for the host too (host deposits, the messengers). The gaps as the host's (2. below): the
      //  running total of the cells' weights a scan of them, its rounding the host's (the sum's
      //  grouping aside), the budget kept
        DAMN_WITH_MKN_GPU({
            using Launcher = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
            auto* const capacity = s.gaps_.data(); // particles + gap per cell, scanned to starts
            s.counts_.resize(1, /*copy=*/false);
            auto* const border_n = s.counts_.data(); // the slack domain's border cells' particles
            double const slack = s.slack_, border = s.border_weight_;
            auto const box = s.slack_domain_;
            s.cell_weights_.resize(cells, /*copy=*/false);
            auto* const before = s.cell_weights_.data(); // the weights of the cells before each
            auto const cell_at = [=] DAMN_ALL(std::size_t c) {
                std::array<int, dim> cell;
                for (std::size_t d = dim; d-- > 0;)
                {
                    auto const e = static_cast<std::size_t>(shell.upper[d] - shell.lower[d] + 1);
                    cell[d]      = shell.lower[d] + static_cast<int>(c % e);
                    c /= e;
                }
                return cell;
            };
            auto const on_edge = [=] DAMN_ALL(auto const& cell) {
                if (!isIn(damn::core::Point<int, dim>{cell}, box))
                    return false;
                for (std::size_t d = 0; d < dim; ++d)
                    if (cell[d] == box.lower[d] or cell[d] == box.upper[d])
                        return true;
                return false;
            };
            auto const weight = [=] DAMN_ALL(auto const& cell) {
                if (!isIn(damn::core::Point<int, dim>{cell}, box))
                    return 0.;
                return on_edge(cell) ? border : 1.;
            };
            Launcher{cells}([=] DAMN_ALL() {
                auto const c = damn::kernel::idx();
                if (c < cells)
                    sizes[c] = 0;
                if (c == 0)
                    border_n[0] = 0;
            });
            DAMN_ASSERT(s.pending_.empty()); // todo: pending particles placed on the device
            Launcher{n}([=] DAMN_ALL() {
                if (auto const i = damn::kernel::idx(); i < n)
                    count(i);
            });
            if (slack > 0)
                Launcher{cells}([=] DAMN_ALL() {
                    auto const c = damn::kernel::idx();
                    if (c < cells and sizes[c] and on_edge(cell_at(c)))
                        Op{border_n[0]} += sizes[c];
                });
            double total_weight = 0;
            if (slack > 0)
            {
                Launcher{cells}([=] DAMN_ALL() {
                    if (auto const c = damn::kernel::idx(); c < cells)
                        before[c] = weight(cell_at(c));
                });
                total_weight = mkn::gpu::exclusive_scan(before, before, cells);
            }
            Launcher{cells}([=] DAMN_ALL() {
                auto const c = damn::kernel::idx();
                if (c >= cells)
                    return;
                chunk_offset_t gap = 0;
                if (slack > 0 and total_weight > 0)
                { // the slack slots' running total rounded, as the host's
                    double const slots = std::floor(slack * static_cast<double>(border_n[0]) + .5);
                    auto const upto
                        = [&](double const w) { return std::floor(slots * w / total_weight + .5); };
                    gap = static_cast<chunk_offset_t>(upto(before[c] + weight(cell_at(c)))
                                                      - upto(before[c]));
                }
                capacity[c] = sizes[c] + gap;
            });
            std::size_t const slots_total = mkn::gpu::exclusive_scan(capacity, starts, cells);
            auto const to                 = [=] DAMN_ALL(std::size_t const i) -> std::size_t {
                return slots[i] == none ? std::numeric_limits<std::size_t>::max()
                                        : starts[cell_idx(i)] + slots[i];
            };
            s.scatter_sorted_(to, n, slots_total);
            if (slack > 0)
            { // the gaps' slots: weight 0, the chunk's cell (the push and the fates run over every
              //  slot), after the scatter swapped the columns in
                auto const fill = s.slot_fillers_();
                Launcher{cells}([=] DAMN_ALL() {
                    auto const c = damn::kernel::idx();
                    if (c >= cells)
                        return;
                    auto const cell = cell_at(c);
                    for (std::size_t j = starts[c] + sizes[c]; j < starts[c] + capacity[c]; ++j)
                        fill(j, cell);
                });
            }
            mkn::gpu::sync();
            s.sorted_      = true;
            s.sorted_size_ = slots_total;
        });
        return;
    }
    std::fill(sizes, sizes + cells, chunk_offset_t{0});
    for (std::size_t i = 0; i < n; ++i)
        count(i);
    // the pending particles' slots in their cells, after the live slots'
    static thread_local std::vector<std::size_t> pending_slots;
    pending_slots.resize(s.pending_.size());
    for (std::size_t j = 0; j < s.pending_.size(); ++j)
    {
        damn::core::Point<int, dim> cell;
        for (std::size_t d = 0; d < dim; ++d)
            cell[d] = s.pending_[j].iCell()[d];
        DAMN_ASSERT(isIn(cell, shell));
        pending_slots[j] = sizes[Chunks<dim>::flat(shell, cell)]++;
    }

    // 2. the gaps (the slack: a fraction of the domain's border cells' particles, over the box's
    //  cells, border cells weighted), the chunks' starts
    auto const box     = s.slack_domain_;
    auto const on_edge = [&](auto const& cell) {
        if (!isIn(damn::core::Point<int, dim>{cell}, box))
            return false;
        for (std::size_t d = 0; d < dim; ++d)
            if (cell[d] == box.lower[d] or cell[d] == box.upper[d])
                return true;
        return false;
    };
    std::size_t border_particles = 0;
    if (s.slack_ > 0)
        for (std::size_t c = 0; c < cells; ++c)
            if (on_edge(cell_of_(c)))
                border_particles += sizes[c];
    auto* const gaps = s.gaps_.data();
    std::fill(gaps, gaps + cells, chunk_offset_t{0});
    if (auto const slack
        = static_cast<std::size_t>(std::llround(s.slack_ * static_cast<double>(border_particles))))
    {
        double total      = 0;
        auto const weight = [&](auto const& cell) {
            if (!isIn(damn::core::Point<int, dim>{cell}, box))
                return 0.;
            for (std::size_t d = 0; d < dim; ++d)
                if (cell[d] == box.lower[d] or cell[d] == box.upper[d])
                    return s.border_weight_;
            return 1.;
        };
        for (std::size_t c = 0; c < cells; ++c)
            total += weight(cell_of_(c));
        // the running total rounded: slack slots in all, each cell its share (an interior cell
        //  whose share is under 1 has one now and then, not never)
        double running        = 0;
        std::size_t allocated = 0;
        for (std::size_t c = 0; c < cells; ++c)
        {
            running += static_cast<double>(slack) * weight(cell_of_(c)) / total;
            auto const upto = static_cast<std::size_t>(std::llround(running));
            gaps[c]         = static_cast<chunk_offset_t>(upto - allocated);
            allocated       = upto;
        }
    }
    std::size_t slots_total = 0;
    for (std::size_t c = 0; c < cells; ++c)
    {
        starts[c] = static_cast<chunk_offset_t>(slots_total);
        slots_total += sizes[c] + gaps[c];
    }

    // 3. the particles into their slots of the scratch storage, swapped in, the gaps filled
    auto const to = [=] DAMN_ALL(std::size_t const i) -> std::size_t {
        return slots[i] == none ? std::numeric_limits<std::size_t>::max()
                                : starts[cell_idx(i)] + slots[i];
    };
    s.scatter_sorted_(to, n, slots_total);
    for (std::size_t j = 0; j < s.pending_.size(); ++j)
    {
        auto const& p = s.pending_[j];
        s.write_slot_(starts[Chunks<dim>::flat(shell, p.iCell())] + pending_slots[j], p);
    }
    s.pending_.clear();
    for (std::size_t c = 0; c < cells; ++c)
        for (std::size_t i = starts[c] + sizes[c]; i < starts[c] + sizes[c] + gaps[c]; ++i)
            filler_(i, c);

    s.sorted_      = true;
    s.sorted_size_ = slots_total;
}

} // namespace plamn::core

#endif /* PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_HPP */
