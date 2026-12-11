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
#include "mkn/gpu/span/floating.hpp"
#include "mkn/kul/span/floating.hpp"
#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core
{

// per cell offsets type: particles per patch fit in 32 bits, and device atomics on it are cheap
using chunk_offset_t = std::uint32_t;

// a chunk's a arrivals split between its head and tail gaps (a <= head + tail): the larger side
//  first, both sides as even after as the room allows
inline std::array<std::size_t, 2> split_arrivals(std::size_t const a, std::size_t const head,
                                                 std::size_t const tail) DAMN_ALL
{
    long const even
        = (static_cast<long>(a) + static_cast<long>(head) - static_cast<long>(tail) + 1) / 2;
    long const most = static_cast<long>(a < head ? a : head);
    std::size_t h   = static_cast<std::size_t>(even < 0 ? 0 : (even > most ? most : even));
    std::size_t t   = a - h;
    if (t > tail)
    {
        t = tail;
        h = a - t;
    }
    return {h, t};
}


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


// the chunks' layout (mkn.kul's FloatingSpanLayout: per cell start, size, head and tail room,
//  expected arrivals, the regions) in the array's memory: managed on the device, its reserve and
//  layout in regions as kernels (mkn.gpu)
template<auto alloc_mode>
using chunk_layout_t = mkn::kul::FloatingSpanLayout<
    chunk_offset_t, std::conditional_t<alloc_mode == damn::AllocatorMode::GPU_UNIFIED,
                                       mkn::gpu::ManagedMemory, mkn::kul::HostMemory>>;

// what a chunked vector holds beside its particles (container_t: its allocator's vector). The
//  chunks placed in regions on the device (each chunk's arrivals reserved within its own, a thread
//  a chunk), packed on the host
template<std::size_t dim, template<typename> typename container_t, auto alloc_mode>
struct ChunkState
{
    using box_t    = damn::core::Box<int, dim>;
    using Layout_t = chunk_layout_t<alloc_mode>;

    ChunkState(box_t const& box = {})
        : box_{box}
    {
    }

    auto& box() const { return box_; }
    auto starts_data() const { return layout_.starts(); }
    auto sizes_data() const { return layout_.sizes(); }

    // the chunks are stale after any change to the particles but resettle / insert / remove,
    //  until the next sort()
    void unsort() { sorted_ = false; }

    // gaps between the chunks (set_slack): 0, none, a sort on every change of cell
    MKN_KUL_FN_SIG_RET bool has_slack() const { return slack_ > 0; }

    // sort()'s gaps: the arrival room (over_alloc, a fraction of the particles of domain's border
    //  cells: particles_def.hpp) spread over domain's cells (the patch's: box() is the cell
    //  map's, larger), its border cells weighted border to 1 inside. A halo (a tile's: its
    //  neighbours' cells, where its crossers land) adds the cells around domain inside `within`,
    //  by layer: the first weighted as domain's border times layers[0], the second times
    //  layers[1], none further (a push moves a particle a cell jump at most). Host sorts only
    struct SlackHalo
    {
        box_t within;
        std::array<double, 2> layers{1., .4};
        // the halo alone (level ghosts: a ghost layer around an empty domain): no gaps in domain,
        //  the room a fraction of the halo's particles
        bool only = false;
    };
    void set_slack(double const fraction, box_t const& domain, double const border = 3,
                   std::optional<SlackHalo> const& halo = std::nullopt)
    {
        slack_         = fraction;
        slack_domain_  = domain;
        border_weight_ = border;
        slack_halo_    = halo;
    }

    // set_slack's settings, relative to the array's box: an array taking another's storage keeps
    //  its own (TileSetVector::adopt)
    struct SlackSettings
    {
        double fraction = 0;
        box_t domain    = {};
        double border   = 3;
        std::optional<SlackHalo> halo{};
    };
    SlackSettings slack_settings() const
    {
        return {slack_, slack_domain_, border_weight_, slack_halo_};
    }
    void set_slack(SlackSettings const& settings)
    {
        set_slack(settings.fraction, settings.domain, settings.border, settings.halo);
    }

    // level ghosts: gaps in the ghost layer around domain only, most next to it (the halo's
    //  layers), the room a fraction of the layer's particles
    void set_ghost_slack(double const fraction, box_t const& domain, double const border = 3)
    {
        set_slack(fraction, domain, border, SlackHalo{box_, {1., .4}, /*only=*/true});
    }

    // a cell outside the slack domain: its halo layer's weight (SlackHalo), else 0
    double halo_weight_(auto const& cell) const
    {
        if (!slack_halo_ or !isIn(damn::core::Point<int, dim>{cell}, slack_halo_->within))
            return 0.;
        int layer = 0; // the cells out from slack_domain_, the furthest direction's
        for (std::size_t d = 0; d < dim; ++d)
            layer = (std::max)({layer, slack_domain_.lower[d] - static_cast<int>(cell[d]),
                                static_cast<int>(cell[d]) - slack_domain_.upper[d]});
        auto const& layers = slack_halo_->layers;
        return layer >= 1 and static_cast<std::size_t>(layer) <= layers.size()
                   ? border_weight_ * layers[static_cast<std::size_t>(layer) - 1]
                   : 0.;
    }

    box_t box_;
    Layout_t layout_{0,
                     {},
                     alloc_mode == damn::AllocatorMode::GPU_UNIFIED
                         ? mkn::kul::FloatingSpanPlacement::regions
                         : mkn::kul::FloatingSpanPlacement::packed};
    container_t<chunk_offset_t> gaps_;   // per cell, after its chunk, sort() scratch
    container_t<chunk_offset_t> slots_;  // per particle slot in its cell, sort() scratch; the
                                         //  device sync's fates before it
    container_t<chunk_offset_t> counts_; // the device sync's counters (kept: no allocation)
    container_t<chunk_offset_t> movers_; // the device resettle's slots of movers / leavers
    container_t<chunk_offset_t> dirty_;  // per cell: the device resettle compacts its chunk
    container_t<double> cell_weights_;   // per cell, the device sort's gap weights' running total
    double slack_       = 0;
    box_t slack_domain_ = {};
    std::optional<SlackHalo> slack_halo_{};
    double border_weight_    = 3;
    bool sorted_             = false;
    std::size_t sorted_size_ = 0;
    // the particles (not the gaps): kept by every change of a chunk's size; not valid between a
    //  REF push and its sync (size() throws)
    std::size_t total_size_ = 0;
    bool size_valid_        = true;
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
    container_t<chunk_offset_t> old_starts_; // per cell, sort()'s: where each chunk was
    typename Layout_t::Moves moves_;         // the layout's slides and moves (kept: no allocation)
    std::vector<double> weights_;            // per cell, the host sort's gap weights
};


template<typename Derived, std::size_t dim, auto alloc_mode>
class ChunkedOps
{
public:
    using box_t      = damn::core::Box<int, dim>;
    using Particle_t = Particle<dim>;

    // the cells the chunks cover
    auto shell() const { return damn::core::grow(self().box(), 1); }
    // the cell of slot i's chunk (a gap: the chunk's before it), walking the chunks: occasional
    //  access only
    std::array<int, dim> slot_cell(std::size_t const i) const
    {
        std::size_t found       = 0;
        std::size_t const cells = chunk_count_();
        for (std::size_t c = 0; c < cells; ++c)
            if (self().sizes_data()[c] > 0 and self().starts_data()[c] <= i)
                found = c;
        return cell_of_(found);
    }

    // particles of cell, as {start, size}
    auto cell_range(auto const& cell) const
    {
        DAMN_ASSERT(self().sorted());
        auto const c = Chunks<dim>::flat(shell(), cell);
        return std::pair<std::size_t, std::size_t>{self().starts_data()[c], self().sizes_data()[c]};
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
            if (auto const n = self().sizes_data()[c]; n > 0)
                fn(cell_of_(c), static_cast<std::size_t>(self().starts_data()[c]),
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
    //  has room (or cell is outside the shell, or the array was appended to since its sort).
    //  Host memory only, as remove: managed memory is not faulted on the host (the device's
    //  arrivals: expected, reserved by kernels, appended)
    bool insert(auto const& particle)
        requires(alloc_mode != damn::AllocatorMode::GPU_UNIFIED);

    // the particle of slot i, in the chunk of cell c (flat), out: the end of the chunk with the
    //  smaller gap next to it fills the hole, so the gaps either side even out
    void remove(std::size_t c, std::size_t i)
        requires(alloc_mode != damn::AllocatorMode::GPU_UNIFIED);

    // after particles' cells changed (a push: its crossers, or every chunk scanned for layouts
    //  with cells in their slots): those keep(cell) (or in the box keep) moved into their new
    //  chunk, the others given to leave(particle), their slots filled from their chunks' tails.
    //  Returns whether it laid the array out again (no room)
    bool resettle(auto const& keep, auto&& leave);

    // arrivals, as AoSPCTS's: each expected in its cell first, then room reserved for them all,
    //  then each appended into a reserved slot (it cannot fail)
    void expect_arrival(auto const& cell) { expect_arrivals(cell, 1); }
    void expect_arrivals(auto const& cell, std::size_t const k);
    // room for the expected arrivals: each chunk's split between its head and tail gaps, the
    //  larger side first, an empty chunk placed mid gap; else the array laid out again with them
    //  in its gaps. Returns whether it laid out
    bool reserve_arrivals();
    void window_stats_();      // PROTOTYPE: the window of spans each short one needed
    bool rebalance_windows_(); // PROTOTYPE
    // whether cell's chunk (flat c) has a reserved slot left
    MKN_KUL_FN_SIG_RET bool reserved_(std::size_t const c) const
    {
        auto const& l = self().layout_;
        return c < l.spans() and l.head_room(c) + l.tail_room(c) > 0;
    }
    // particles whole (their cells known): expected, reserved once, appended
    void append_all(auto const& particles)
    {
        if (std::empty(particles)) // reserve_arrivals would still walk every cell
            return;
        for (auto const& p : particles)
            expect_arrival(p.iCell());
        reserve_arrivals();
        for (auto const& p : particles)
            append_reserved(p);
    }
    void append_reserved(auto const& particle)
    {
        damn::core::Point<int, dim> cell;
        for (std::size_t d = 0; d < dim; ++d)
            cell[d] = particle.iCell()[d];
        self().write_slot_(claim_(Chunks<dim>::flat(shell(), cell)), particle);
    }

    // the chunks moved onto box (a tile's new one, a regrid reusing an old tile's array): those
    //  of the cells in both shells kept where they are (the common cells keep their order: no
    //  particle moves), new cells' chunks empty, the particles of cells only in the old shell to
    //  out(particle), their slots gaps
    void rebox(box_t const& box, auto&& out);
    // the particles in cell's chunk (0: outside the shell)
    MKN_KUL_FN_SIG_RET std::size_t chunk_size(auto const& cell) const;
    // that's chunk of cell (another array of this type: a neighbour tile's, its halo holding the
    //  cell) into reserved slots here (expect_arrivals(cell, its size) and reserve_arrivals()
    //  first): copied whole, column by column, not particle by particle
    void take_chunk(Derived const& that, auto const& cell);
    // cell's chunk emptied, its slots gaps (its particles taken by the tile owning the cell)
    void clear_chunk(auto const& cell);

    // counting sort by cell over shell(), the particles moved whole, chunks laid out with the
    //  slack's gaps between them (weight 0 slots, dropped: gaps)
    void sort();

    // every chunk empty and the array sorted, without a sort: an emptied array's (clear)
    void empty_chunks();

    // the chunks' sizes as read (a restart's counts, the slots in cell order without gaps): their
    //  starts from them, the array laid out as it is
    void adopt_counts()
    {
        auto& s           = self();
        std::size_t start = 0;
        auto const cells  = chunk_count_();
        auto const v      = s.layout_.view();
        for (std::size_t c = 0; c < cells; ++c)
        {
            v.starts[c] = static_cast<chunk_offset_t>(start);
            v.head[c] = v.tail[c] = 0;
            start += v.sizes[c];
        }
        DAMN_ASSERT(start == s.slots());
        s.layout_.adopt(start); // no regions (the device's): the next reservation lays out
        s.sorted_      = true;
        s.sorted_size_ = s.slots();
        s.total_size_  = start;
    }

    // sorted without gaps: the particles only, in cell order (e.g. to be written out); sort()
    //  lays the gaps out again
    void compact()
    {
        if (auto const cells = chunk_count_(); cells > 0)
        { // its unclaimed reservations dropped: the layout would keep them (as tail room)
            auto const v = self().layout_.view();
            damn::core::mem::fill<alloc_mode>(v.head, cells, chunk_offset_t{0});
            damn::core::mem::fill<alloc_mode>(v.tail, cells, chunk_offset_t{0});
        }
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
        self().size_valid_     = false; // the push's leavers counted by its sync (resettle)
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


    // the chunks of the cells drop(cell) emptied, their slots gaps (the array as sorted as it was)
    void drop_chunks(auto&& drop)
    {
        std::size_t const cells = chunk_count_();
        for (std::size_t c = 0; c < cells; ++c)
            if (std::size_t const n = self().sizes_data()[c]; n > 0 and drop(cell_of_(c)))
            {
                for (std::size_t i = self().starts_data()[c]; i < self().starts_data()[c] + n; ++i)
                    filler_(i, c);
                self().total_size_ -= n;
                self().layout_.clear(c);
            }
    }

    // the particles of the chunks of the cells take(cell) appended to dst (its arrivals reserved
    //  first), those chunks emptied here (todo: on the device)
    void move_chunks(auto& dst, auto&& take)
    {
        for_each_slot([&](std::size_t, auto const& cell) {
            if (take(cell))
                dst.expect_arrival(cell);
        });
        dst.reserve_arrivals();
        for_each_slot([&](std::size_t const i, auto const& cell) {
            if (take(cell))
                dst.append_reserved(self().copy(i, cell));
        });
        drop_chunks(take);
    }

    // fn(slot, cell) per particle's slot, its chunk's cell. Not between a push and its sync (the
    //  crossers' cells are not the chunks')
    void for_each_slot(auto&& fn) const
    {
        if constexpr (requires { self().crossers_; })
            DAMN_ASSERT(!self().crossers_valid_ or self().crossers_.empty());
        std::size_t const cells = chunk_count_();
        for (std::size_t c = 0; c < cells; ++c)
        {
            auto const cell = cell_of_(c);
            for (std::size_t i = self().starts_data()[c];
                 i < self().starts_data()[c] + self().sizes_data()[c]; ++i)
                fn(i, cell);
        }
    }

    // fn(particle) per particle, whole (loops, not for_each_slot: a lambda capturing fn would
    //  take its visibility, hidden for the python modules')
    void for_each_particle(auto&& fn) const
    {
        if constexpr (requires { self().crossers_; })
            DAMN_ASSERT(!self().crossers_valid_ or self().crossers_.empty());
        std::size_t const cells = chunk_count_();
        for (std::size_t c = 0; c < cells; ++c)
        {
            auto const cell = cell_of_(c);
            for (std::size_t i = self().starts_data()[c];
                 i < self().starts_data()[c] + self().sizes_data()[c]; ++i)
                if constexpr (Derived::cells_in_slots)
                    fn(self().copy(i));
                else
                    fn(self().copy(i, cell));
        }
    }

    // a gap slot of chunk c (flat): weight 0, the chunk's cell
    void filler_(std::size_t const i, std::size_t const c) { self().write_filler_(i, cell_of_(c)); }

    // the chunks there are: none before an array's first sort
    std::size_t chunk_count_() const
    {
        if constexpr (requires { self().layout_; })
            return self().layout_.spans();
        else
            return self().cells_;
    }


protected:
    auto& self() { return static_cast<Derived&>(*this); }
    auto& self() const { return static_cast<Derived const&>(*this); }


    // a reserved slot of chunk c (flat): its head's while reserved, else its tail's
    std::size_t claim_(std::size_t const c)
    {
        DAMN_ASSERT(reserved_(c));
        ++self().total_size_;
        return self().layout_.claim(c);
    }

    // a layout's slides carried out over the columns, each slot a slide leaves a gap (its cell
    //  is not read: weight 0)
    void carry_slides_(auto const& slides)
    {
        for (auto const& m : slides)
            for (std::size_t i = 0; i < m.count; ++i)
            {
                self().move_slot_(m.to + i, m.from + i);
                filler_(m.from + i, 0);
            }
    }

    // the crossers' slots (holes, weight 0) filled from their chunks' tails (each chunk's
    //  crossers are consecutive and ascending: one pass per chunk)
    void fill_holes_();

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
};


template<typename Derived, std::size_t dim, auto alloc_mode>
bool ChunkedOps<Derived, dim, alloc_mode>::insert(auto const& particle)
    requires(alloc_mode != damn::AllocatorMode::GPU_UNIFIED)
{
    if (!self().sorted()) // appended to since: the chunks no longer bound the particles
        return false;
    auto const shell = this->shell();
    damn::core::Point<int, dim> cell;
    for (std::size_t d = 0; d < dim; ++d)
        cell[d] = particle.iCell()[d];
    if (!isIn(cell, shell) or chunk_count_() != shell.size())
        return false;
    static thread_local typename Derived::Layout_t::Moves slides;
    slides.clear();
    auto const slot = self().layout_.insert(Chunks<dim>::flat(shell, cell), slides);
    carry_slides_(slides);
    if (!slot)
        return false;
    self().write_slot_(*slot, particle);
    ++self().total_size_;
    return true;
}

template<typename Derived, std::size_t dim, auto alloc_mode>
void ChunkedOps<Derived, dim, alloc_mode>::remove(std::size_t const c, std::size_t const i)
    requires(alloc_mode != damn::AllocatorMode::GPU_UNIFIED)
{
    DAMN_ASSERT(self().sizes_data()[c] > 0 and i >= self().starts_data()[c]
                and i < self().starts_data()[c] + self().sizes_data()[c]);
    auto const m = self().layout_.remove(c, i);
    if (m.count)
        self().move_slot_(m.to, m.from);
    filler_(m.from, c);
    --self().total_size_;
}

template<typename Derived, std::size_t dim, auto alloc_mode>
void ChunkedOps<Derived, dim, alloc_mode>::fill_holes_()
{
    for (std::size_t k = 0; k < self().crossers_.size();)
    {
        auto const c = self().crossers_[k].from;
        auto& n      = self().layout_.view().sizes[c];
        auto end     = static_cast<std::size_t>(self().starts_data()[c]) + n;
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
        self().total_size_ -= n - (end - self().starts_data()[c]);
        n = static_cast<std::remove_reference_t<decltype(n)>>(end - self().starts_data()[c]);
    }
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
    auto& crossers = self().crossers_;
    if constexpr (Derived::cells_in_slots)
    {
        if (self().crossers_valid_)
            for (auto& x : crossers)
                x.to = self().cell_at_(x.slot);
        else
        { // no record: every chunk scanned
            crossers.clear();
            for (std::size_t c = 0; c < chunk_count_(); ++c)
            {
                auto const cell = cell_of_(c);
                for (std::size_t i = self().starts_data()[c];
                     i < self().starts_data()[c] + self().sizes_data()[c]; ++i)
                    if (auto const at = self().cell_at_(i); at != cell)
                        crossers.push_back({i, c, at});
            }
        }
    }
    else
        DAMN_ASSERT(self().crossers_valid_ or crossers.empty()); // only the push's record tells
    self().crossers_valid_ = false;

    // 1. fates: the kept ones expected in their new chunk and copied out (the thread's scratch:
    //  patches resettle concurrently), the others given away; every crosser's slot a hole
    static thread_local std::vector<Particle_t> moved;
    moved.clear();
    for (auto const& x : crossers)
    {
        auto const p = [&]() {
            if constexpr (Derived::cells_in_slots)
                return self().copy(x.slot);
            else
                return self().copy(x.slot, x.to);
        }();
        if (kept(x.to))
        {
            expect_arrival(x.to);
            moved.push_back(p);
        }
        else
            leave(p);
        self().set_weight_(x.slot, 0);
    }
    // 2. the holes filled from their chunks' tails: the room they leave is the arrivals' too
    fill_holes_();
    crossers.clear();
    // 3. room for the kept ones, then each into a reserved slot
    bool const laid_out = reserve_arrivals();
    for (auto const& p : moved)
        append_reserved(p);
    self().size_valid_ = true;
    return laid_out;
}


template<typename Derived, std::size_t dim, auto alloc_mode>
void ChunkedOps<Derived, dim, alloc_mode>::rebox(box_t const& box, auto&& out)
{
    DAMN_ASSERT(self().sorted());
    auto& s              = self();
    auto const old_shell = shell();
    auto const new_shell = damn::core::grow(box, 1);
    // the old shell's cells outside the new one: their particles out, their slots gaps
    for (std::size_t c = 0; c < old_shell.size(); ++c)
        if (auto const cell = cell_of_(c);
            s.sizes_data()[c] > 0 and !isIn(damn::core::Point<int, dim>{cell}, new_shell))
        {
            auto const at = static_cast<std::size_t>(s.starts_data()[c]);
            auto const n  = static_cast<std::size_t>(s.sizes_data()[c]);
            for (std::size_t i = at; i < at + n; ++i)
            {
                if constexpr (Derived::cells_in_slots)
                    out(s.copy(i));
                else
                    out(s.copy(i, cell));
                s.set_weight_(i, 0);
            }
            s.total_size_ -= n;
        }
    // the new chunks, in the new shell's order: a common cell's where it is, a new one empty at
    //  the end of the chunk before it
    static thread_local std::vector<chunk_offset_t> starts, sizes;
    starts.assign(new_shell.size(), 0), sizes.assign(new_shell.size(), 0);
    chunk_offset_t end = 0;
    std::size_t k      = 0;
    damn::core::for_each_point(new_shell, [&](auto const& cell) {
        if (isIn(damn::core::Point<int, dim>{cell}, old_shell))
        {
            auto const c = Chunks<dim>::flat(old_shell, cell);
            starts[k] = s.starts_data()[c], sizes[k] = s.sizes_data()[c];
            end = starts[k] + sizes[k];
        }
        else
            starts[k] = end;
        ++k;
    });
    s.box_ = box;
    s.layout_.resize(starts.size()); // the new shell's chunks, nothing reserved or expected
    auto const v = s.layout_.view();
    std::copy(starts.begin(), starts.end(), v.starts);
    std::copy(sizes.begin(), sizes.end(), v.sizes);
    s.layout_.adopt(s.slots()); // the block as it is (no regions: the next reservation lays out)
    s.crossers_.clear();
    s.crossers_valid_ = false;
}

template<typename Derived, std::size_t dim, auto alloc_mode>
std::size_t ChunkedOps<Derived, dim, alloc_mode>::chunk_size(auto const& cell) const
{
    damn::core::Point<int, dim> p;
    for (std::size_t d = 0; d < dim; ++d)
        p[d] = cell[d];
    auto const shell = this->shell();
    return isIn(p, shell) ? self().sizes_data()[Chunks<dim>::flat(shell, p)] : 0;
}

template<typename Derived, std::size_t dim, auto alloc_mode>
void ChunkedOps<Derived, dim, alloc_mode>::take_chunk(Derived const& that, auto const& cell)
{
    auto& s      = self();
    auto const c = Chunks<dim>::flat(shell(), cell);
    auto const t = Chunks<dim>::flat(that.shell(), cell);
    auto const k = static_cast<std::size_t>(that.sizes_data()[t]);
    if (k == 0)
        return;
    auto const from = static_cast<std::size_t>(that.starts_data()[t]);
    // the reserved slots: the head's first (before the chunk), then the tail's (after it)
    DAMN_ASSERT(k <= s.layout_.head_room(c) + s.layout_.tail_room(c));
    auto const taken = s.layout_.take(c, k);
    s.copy_slots_from_(taken.head_at, that, from, taken.head_n);
    s.copy_slots_from_(taken.tail_at, that, from + taken.head_n, taken.tail_n);
    s.total_size_ += k;
}

template<typename Derived, std::size_t dim, auto alloc_mode>
void ChunkedOps<Derived, dim, alloc_mode>::clear_chunk(auto const& cell)
{
    auto& s       = self();
    auto const c  = Chunks<dim>::flat(shell(), cell);
    auto const n  = static_cast<std::size_t>(s.sizes_data()[c]);
    auto const at = static_cast<std::size_t>(s.starts_data()[c]);
    for (std::size_t i = at; i < at + n; ++i)
        s.set_weight_(i, 0);
    s.layout_.clear(c);
    s.total_size_ -= n;
}

template<typename Derived, std::size_t dim, auto alloc_mode>
void ChunkedOps<Derived, dim, alloc_mode>::expect_arrivals(auto const& cell, std::size_t const k)
{
    auto& s          = self();
    auto const shell = this->shell();
    if (chunk_count_() != shell.size()) // never laid out: no chunks yet
        s.layout_.resize(shell.size());
    damn::core::Point<int, dim> p;
    for (std::size_t d = 0; d < dim; ++d)
        p[d] = cell[d];
    DAMN_ASSERT(isIn(p, shell));
    s.layout_.expect(Chunks<dim>::flat(shell, p), k);
}


// PROTOTYPE: for each short span (its arrivals past the free slots either side), the smallest
//  w with the spans [k - w, k + w] holding as many free slots as their arrivals
struct WindowStats
{
    std::mutex m;
    std::map<std::size_t, std::size_t> hist; // w (spans) -> count
    std::size_t fallbacks = 0, shorts = 0, global = 0, cells = 0, row = 0, need = 0, held = 0;
    std::map<std::array<bool, 3>, std::size_t> globals; // slack, no free slot, empty
    std::size_t rebalanced = 0, still_short = 0, windows = 0, moved = 0, window_spans = 0,
                stencil_short = 0;
    std::map<std::array<int, 2>, std::size_t> short_at; // edge distance (4: 4+), stencils wide
    std::size_t max_in_flight = 0;
    std::map<std::size_t, std::size_t> widths; // stencils wide -> windows
    ~WindowStats()
    {
        std::fprintf(stderr, "WINDOW max_in_flight %zu\n", max_in_flight);
        for (auto const& [k, c] : widths)
            std::fprintf(stderr, "WINDOW width %zu stencils: %zu\n", k, c);
        for (auto const& [k, c] : short_at)
            std::fprintf(stderr, "WINDOW short edge %d stencils %d: %zu\n", k[0], k[1], c);
        if (!fallbacks)
            return;
        std::fprintf(stderr, "WINDOW fallbacks %zu shorts %zu global %zu (cells %zu row %zu)\n",
                     fallbacks, shorts, global, cells, row);
        std::fprintf(stderr, "WINDOW global: needed %zu held %zu\n", need, held);
        std::fprintf(stderr,
                     "WINDOW rebalanced %zu still_short %zu windows %zu spans %zu moved %zu "
                     "stencil_short %zu\n",
                     rebalanced, still_short, windows, window_spans, moved, stencil_short);
        for (auto const& [k, c] : globals)
            std::fprintf(stderr, "WINDOW global slack %d nofree %d empty %d: %zu\n", k[0], k[1],
                         k[2], c);
        for (auto const& [w, c] : hist)
            std::fprintf(stderr, "WINDOW w %zu: %zu\n", w, c);
    }
};
inline WindowStats window_stats;

template<typename Derived, std::size_t dim, auto alloc_mode>
bool ChunkedOps<Derived, dim, alloc_mode>::reserve_arrivals()
{
    DAMN_LOG_SCOPE(3, "SoAChunked::reserve_arrivals");
    auto& s = self();
    if (chunk_count_() != this->shell().size() or !*s.layout_.state().expected)
        return false; // none expected
    if (!s.sorted())
    { // the chunks no longer bound the particles: laid out with the arrivals in its gaps
        sort();
        return true;
    }
    auto& slides = s.moves_;
    slides.clear();
    bool const fits = s.layout_.reserve(slides); // the device's in regions: kernels
    carry_slides_(slides);
    if (fits)
        return false;
    if constexpr (alloc_mode != damn::AllocatorMode::GPU_UNIFIED)
    { // PROTOTYPE: the short spans' windows laid out again in place, then reserved again
        window_stats_();
        if (std::getenv("PLAMN_WINDOWS") and rebalance_windows_())
        {
            slides.clear();
            bool const now = s.layout_.reserve(slides);
            carry_slides_(slides);
            std::lock_guard<std::mutex> lock{window_stats.m};
            ++(now ? window_stats.rebalanced : window_stats.still_short);
            if (now)
                return false;
        }
    }
    sort(); // laid out again, the arrivals in each chunk's room
    return true;
}



template<typename Derived, std::size_t dim, auto alloc_mode>
void ChunkedOps<Derived, dim, alloc_mode>::window_stats_()
{
    auto& s                 = self();
    auto const v            = s.layout_.view();
    auto const* const arr   = s.layout_.state().arrivals;
    std::size_t const spans = v.spans;
    // free slots after span k up to the next span holding any (packed: sizes only, head/tail 0)
    std::vector<std::size_t> lo(spans), hi(spans);
    {
        std::size_t prev_end = 0;
        for (std::size_t k = 0; k < spans; ++k)
        {
            lo[k] = prev_end;
            if (v.sizes[k])
                prev_end = std::size_t{v.starts[k]} + v.sizes[k];
        }
        std::size_t next_start = v.capacity;
        for (std::size_t k = spans; k-- > 0;)
        {
            hi[k] = next_start;
            if (v.sizes[k])
                next_start = v.starts[k];
        }
    }
    std::vector<std::size_t> sz(spans + 1, 0), ar(spans + 1, 0);
    for (std::size_t k = 0; k < spans; ++k)
        sz[k + 1] = sz[k] + v.sizes[k], ar[k + 1] = ar[k] + arr[k];
    auto const fits = [&](std::size_t i, std::size_t j) { // spans [i, j]
        auto const room = hi[j] - lo[i] - (sz[j + 1] - sz[i]);
        return room >= ar[j + 1] - ar[i];
    };
    std::lock_guard<std::mutex> lock{window_stats.m};
    ++window_stats.fallbacks;
    window_stats.cells = spans;
    auto const sh      = this->shell();
    window_stats.row   = static_cast<std::size_t>(sh.upper[dim - 1] - sh.lower[dim - 1] + 1);
    if (!fits(0, spans - 1))
    {
        auto const room = v.capacity - sz[spans];
        ++window_stats.globals[{s.slack_ > 0, room == 0, sz[spans] == 0}];
        window_stats.need += ar[spans], window_stats.held += sz[spans];
        ++window_stats.global;
        return;
    }
    for (std::size_t k = 0; k < spans; ++k)
    {
        if (!arr[k] or fits(k, k))
            continue;
        ++window_stats.shorts;
        std::size_t w = 1;
        while (!fits(k > w ? k - w : 0, (std::min)(k + w, spans - 1)))
            ++w;
        ++window_stats.hist[w];
    }
}


// PROTOTYPE: each short span's window (the fewest spans either side holding as many free slots
//  as their arrivals) laid out again within its own slots: each span its arrivals and an even
//  share of the window's spare slots, centred; the values moved in place (the moves keep the
//  spans' order: those down ascending, then those up descending, nothing overwritten). False: no
//  window fits (the array's free slots short of its arrivals)
template<typename Derived, std::size_t dim, auto alloc_mode>
bool ChunkedOps<Derived, dim, alloc_mode>::rebalance_windows_()
{
    auto& s                 = self();
    auto const v            = s.layout_.view();
    auto const* const arr   = s.layout_.state().arrivals;
    std::size_t const spans = v.spans;
    if (spans == 0)
        return false;
    std::vector<std::size_t> lo(spans), hi(spans), sz(spans + 1), ar(spans + 1);
    auto const bounds = [&]() {
        std::size_t prev_end = 0;
        for (std::size_t k = 0; k < spans; ++k)
        {
            lo[k] = prev_end;
            if (v.sizes[k])
                prev_end = std::size_t{v.starts[k]} + v.sizes[k];
        }
        std::size_t next_start = v.capacity;
        for (std::size_t k = spans; k-- > 0;)
        {
            hi[k] = next_start;
            if (v.sizes[k])
                next_start = v.starts[k];
        }
        sz[0] = ar[0] = 0;
        for (std::size_t k = 0; k < spans; ++k)
            sz[k + 1] = sz[k] + v.sizes[k], ar[k + 1] = ar[k] + arr[k];
    };
    bounds();
    auto const room
        = [&](std::size_t i, std::size_t j) { return hi[j] - lo[i] - (sz[j + 1] - sz[i]); };
    auto const fits = [&](std::size_t i, std::size_t j) { return room(i, j) >= ar[j + 1] - ar[i]; };
    if (!fits(0, spans - 1))
        return false;
    using Move = typename std::decay_t<decltype(s.layout_)>::Move;
    std::vector<Move> down, up;
    std::size_t windows = 0, moved = 0, window_spans = 0, stencil_short = 0;
    for (std::size_t k = 0; k < spans; ++k)
    {
        if (!arr[k] or fits(k, k))
            continue;
        // the stencil's flat extent: every neighbour (3^dim) of k's cell within it
        std::size_t w = 0;
        {
            auto const sh      = this->shell();
            std::size_t stride = 1;
            for (std::size_t d = dim; d-- > 0;)
            {
                w += stride;
                stride *= static_cast<std::size_t>(sh.upper[d] - sh.lower[d] + 1);
            }
        }
        std::size_t const stencil = w;
        for (std::size_t g = 1; g < 4 and !fits(k > w ? k - w : 0, (std::min)(k + w, spans - 1));
             ++g)
            w += stencil; // a stencil more each side, up to 4
        std::size_t const i = k > w ? k - w : 0, j = (std::min)(k + w, spans - 1);
        if (!fits(i, j))
        {
            ++stencil_short;
            { // PROTOTYPE: how far from the shell's edge, the window it needed
                auto const cell = cell_of_(k);
                auto const sh   = this->shell();
                int edge        = 1 << 20;
                for (std::size_t d = 0; d < dim; ++d)
                    edge = (std::min)({edge, cell[d] - sh.lower[d], sh.upper[d] - cell[d]});
                std::size_t x = w;
                while (!fits(k > x ? k - x : 0, (std::min)(k + x, spans - 1)) and x < spans)
                    x += w;
                std::lock_guard<std::mutex> lock{window_stats.m};
                ++window_stats.short_at[{(std::min)(edge, 4), static_cast<int>(x / w)}];
            }
            continue;
        }
        std::size_t const n = j - i + 1, spare = room(i, j) - (ar[j + 1] - ar[i]);
        // the new starts, the moves
        down.clear(), up.clear();
        std::size_t pos = lo[i];
        for (std::size_t c = i; c <= j; ++c)
        {
            std::size_t const share = spare / n + (c - i < spare % n ? 1 : 0);
            std::size_t const free  = arr[c] + share;
            std::size_t const start = pos + free / 2;
            if (v.sizes[c] and start != v.starts[c])
            {
                Move const m{v.starts[c], static_cast<chunk_offset_t>(start), v.sizes[c]};
                (start < v.starts[c] ? down : up).push_back(m);
                moved += v.sizes[c];
            }
            v.starts[c] = static_cast<chunk_offset_t>(start);
            pos += v.sizes[c] + free;
        }
        DAMN_ASSERT(pos == hi[j]);
        for (auto const& m : down) // ascending, each slot ascending
            for (std::size_t x = 0; x < m.count; ++x)
                s.move_slot_(m.to + x, m.from + x);
        for (auto it = up.rbegin(); it != up.rend(); ++it) // descending, each slot descending
            for (std::size_t x = it->count; x-- > 0;)
                s.move_slot_(it->to + x, it->from + x);
        // every slot of the window outside the spans: a gap
        std::size_t at = lo[i];
        for (std::size_t c = i; c <= j; ++c)
            if (v.sizes[c])
            {
                for (; at < v.starts[c]; ++at)
                    filler_(at, 0);
                at = std::size_t{v.starts[c]} + v.sizes[c];
            }
        for (; at < hi[j]; ++at)
            filler_(at, 0);
        ++windows, window_spans += n;
        {
            std::size_t in_flight = 0;
            for (auto const& m : down)
                in_flight += m.count;
            for (auto const& m : up)
                in_flight += m.count;
            std::lock_guard<std::mutex> lock{window_stats.m};
            window_stats.max_in_flight = (std::max)(window_stats.max_in_flight, in_flight);
            ++window_stats.widths[w / stencil];
        }
        bounds();
    }
    std::lock_guard<std::mutex> lock{window_stats.m};
    window_stats.windows += windows, window_stats.moved += moved,
        window_stats.window_spans += window_spans, window_stats.stencil_short += stencil_short;
    return true;
}


template<typename Derived, std::size_t dim, auto alloc_mode>
void ChunkedOps<Derived, dim, alloc_mode>::empty_chunks()
{
    auto& s = self();
    s.layout_.resize(this->shell().size()); // every chunk empty, nothing reserved (on the device:
                                            //  zeroed there)
    s.crossers_.clear();
    s.crossers_valid_ = false;
    s.sorted_         = true;
    s.sorted_size_    = 0;
    s.total_size_     = 0;
    s.size_valid_     = true;
}


template<typename Derived, std::size_t dim, auto alloc_mode>
void ChunkedOps<Derived, dim, alloc_mode>::sort()
{
    DAMN_LOG_SCOPE(2, "SoAChunked::sort");
    auto static constexpr gpu = alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
    using Op                  = damn::core::Operators<chunk_offset_t, /*atomic=*/gpu, /*GPU=*/gpu>;
    [[maybe_unused]] auto static constexpr none
        = std::numeric_limits<chunk_offset_t>::max(); // a gap's slot

    auto& s                 = self();
    auto const shell        = this->shell();
    std::size_t const n     = s.slots();
    std::size_t const cells = shell.size();
    if (chunk_count_() != cells)
    { // never laid out: no chunks yet (layouts without cells in their slots: no particles)
        DAMN_ASSERT(Derived::cells_in_slots or n == 0);
        s.layout_.resize(cells);
    }
    auto const v = s.layout_.view();

    if constexpr (!Derived::cells_in_slots)
    { // every live slot is in its own cell's chunk: the chunks' sizes stand, each chunk is copied
      //  whole from where it starts now (old_starts_). Not between a push and its resettle
        DAMN_ASSERT(!s.crossers_valid_ or s.crossers_.empty());
        s.old_starts_.resize(cells, /*copy=*/false);
        damn::core::mem::copy<alloc_mode>(s.old_starts_.data(), v.starts, cells);
    }
    s.gaps_.resize(cells, /*copy=*/false);
    s.slots_.resize(n, /*copy=*/false);
    auto* const sizes  = v.sizes;
    auto* const slots  = s.slots_.data();
    auto* const starts = v.starts;
    auto* const gaps   = s.gaps_.data();
    // 1. layouts with cells in their slots: each particle's slot in its cell, the cells' sizes
    //  (gaps: weight 0, dropped), then where it goes (to); else the chunks' sizes stand
    auto const per_slot = [&]() {
        if constexpr (Derived::cells_in_slots)
        {
            auto const weights  = s.slot_weights_();
            auto const cells_of = s.slot_cells_();
            auto const cell_idx = [=] DAMN_ALL(std::size_t const i) {
                auto const cell = cells_of(i);
                DAMN_ASSERT(isIn(damn::core::Point{cell}, shell));
                return Chunks<dim>::flat(shell, cell);
            };
            auto const count = [=] DAMN_ALL(std::size_t const i) {
                slots[i] = weights(i) == 0 ? none : Op{sizes[cell_idx(i)]}.increment_return_old();
            };
            auto const to = [=] DAMN_ALL(std::size_t const i) -> std::size_t {
                return slots[i] == none ? std::numeric_limits<std::size_t>::max()
                                        : starts[cell_idx(i)] + slots[i];
            };
            return std::make_tuple(count, to);
        }
        else
            return std::make_tuple(0, 0);
    }();
    [[maybe_unused]] auto const count             = std::get<0>(per_slot);
    [[maybe_unused]] auto const to                = std::get<1>(per_slot);
    [[maybe_unused]] auto const* const old_starts = s.old_starts_.data();
    auto& moves                                   = s.moves_; // not used: the copy is the sort's
    moves.clear();
    if constexpr (gpu)
    { // on the device: the gaps a kernel (the running total of the cells' weights a scan of them,
      //  its rounding the host's, the sum's grouping aside, the budget kept), the layout in
      //  regions as kernels (mkn.gpu: each chunk centred in its region, its arrivals reserved in
      //  it), the chunks copied, the gaps filled, a sync: sort() returns the array ready for the
      //  host too (host deposits, the messengers)
        static_assert(!Derived::cells_in_slots, "chunked layouts with cells in their slots: host");
        DAMN_WITH_MKN_GPU({
            using Launcher = damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>;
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
                if (damn::kernel::idx() == 0)
                    border_n[0] = 0;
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
                gaps[c] = gap;
            });
            mkn::gpu::sync();
            s.layout_.layout(moves, gaps); // synchronised
            std::size_t const slots_total = s.layout_.capacity();
            auto const state              = s.layout_.state();
            auto const* const regions     = state.regions;
            s.copy_chunks_(old_starts, starts, sizes, cells, slots_total);
            auto const fill = s.slot_fillers_();
            Launcher{cells}([=] DAMN_ALL() {
                auto const c = damn::kernel::idx();
                if (c >= cells)
                    return;
                auto const cell = cell_at(c);
                for (std::size_t j = regions[c]; j < starts[c]; ++j)
                    fill(j, cell);
                for (std::size_t j = starts[c] + sizes[c]; j < regions[c + 1]; ++j)
                    fill(j, cell);
            });
            mkn::gpu::sync();
            s.sorted_      = true;
            s.sorted_size_ = slots_total;
        });
        return;
    }
    if constexpr (Derived::cells_in_slots)
    {
        std::fill(sizes, sizes + cells, chunk_offset_t{0});
        for (std::size_t i = 0; i < n; ++i)
            count(i);
    }

    // 2. the gaps (the slack: a fraction of the domain's border cells' particles, over the box's
    //  cells, border cells weighted: the running total rounded, each cell its share, an interior
    //  cell whose share is under 1 has one now and then, not never), the chunks laid out
    auto const box     = s.slack_domain_;
    auto const on_edge = [&](auto const& cell) {
        if (!isIn(damn::core::Point<int, dim>{cell}, box))
            return false;
        for (std::size_t d = 0; d < dim; ++d)
            if (cell[d] == box.lower[d] or cell[d] == box.upper[d])
                return true;
        return false;
    };
    bool const halo_only         = s.slack_halo_ and s.slack_halo_->only;
    std::size_t border_particles = 0; // the halo's own, halo_only
    if (s.slack_ > 0)
        for (std::size_t c = 0; c < cells; ++c)
            if (halo_only ? s.halo_weight_(cell_of_(c)) > 0 : on_edge(cell_of_(c)))
                border_particles += sizes[c];
    auto const slack
        = static_cast<std::size_t>(std::llround(s.slack_ * static_cast<double>(border_particles)));
    auto& weights = s.weights_;
    weights.resize(cells);
    for (std::size_t c = 0; c < cells; ++c)
        weights[c] = [&](auto const& cell) {
            if (slack == 0)
                return 0.;
            if (!isIn(damn::core::Point<int, dim>{cell}, box))
                return s.halo_weight_(cell);
            if (halo_only)
                return 0.;
            for (std::size_t d = 0; d < dim; ++d)
                if (cell[d] == box.lower[d] or cell[d] == box.upper[d])
                    return s.border_weight_;
            return 1.;
        }(cell_of_(c));
    mkn::kul::spread_by_weight(static_cast<chunk_offset_t>(slack), std::span{weights},
                               std::span{gaps, cells});
    s.layout_.layout(moves, gaps); // the arrivals each chunk's tail room
    std::size_t const slots_total = s.layout_.capacity();

    // 3. the particles into their slots of the scratch storage, swapped in, the gaps filled
    if constexpr (Derived::cells_in_slots)
        s.scatter_sorted_(to, n, slots_total);
    else
        s.copy_chunks_(old_starts, starts, sizes, cells, slots_total);
    for (std::size_t c = 0; c < cells; ++c)
        for (std::size_t i = starts[c] + sizes[c]; i < starts[c] + sizes[c] + v.tail[c] + gaps[c];
             ++i)
            filler_(i, c);

    s.sorted_      = true;
    s.sorted_size_ = slots_total;
    if constexpr (Derived::cells_in_slots) // the gaps' holes dropped
    {
        s.total_size_ = 0;
        for (std::size_t c = 0; c < cells; ++c)
            s.total_size_ += sizes[c];
    }
}

} // namespace plamn::core

#endif /* PLAMN_CORE_DATA_PARTICLES_MUTATORS_CHUNKED_HPP */
