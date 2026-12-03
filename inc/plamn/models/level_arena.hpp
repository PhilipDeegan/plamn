#ifndef PLAMN_MODELS_LEVEL_ARENA_HPP
#define PLAMN_MODELS_LEVEL_ARENA_HPP

// one set's memory on a level: a region per field, each the level's capacity, every local
//  patch's slice of it at its slot: doc/models/level_sets.md

#include "plamn/models/set_spec.hpp"

#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/operators.hpp"
#include "damn/core/memory/span_moves.hpp"
#include "damn/core/vector.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/math.hpp"
#include "mkn/kul/span.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace plamn::models
{
template<auto alloc_mode>
class LevelArena
{
public:
    // a slice's first value aligned to this many values: the CPU allocator's alignment
    //  (damn::aligned_bytes, as vectorised loops expect; managed memory is aligned more)
    static constexpr std::size_t align = damn::aligned_bytes / sizeof(double);

    struct Slice
    {
        double* data;
        std::size_t size;
    };

    // a patch coming in (a regrid's, laid out elsewhere): its slot, its slices' sizes per
    //  field, and where its values are (from: per field, empty when none move)
    struct Incoming
    {
        std::size_t slot;
        std::vector<std::size_t> sizes;
        std::vector<Slice> from;
    };

    // the set laid out on the level's local patches (their layouts, in the level's order: patch p
    //  at slot p), a field's slice values(layout, qty) long: true if it grew, the old memory then
    //  kept (previous()) until release_previous(), for a caller moving values from it; values in
    //  place are left as they were, not set
    template<typename Scalar, typename Layout>
    bool layout(SetSpec<Scalar> const& set, std::vector<Layout> const& layouts, auto&& values)
    {
        n_fields_    = set.fields.size();
        moves_       = set.on_regrid == OnRegrid::move;
        auto const n = layouts.size();
        offsets_.assign(n_fields_ * n, 0);
        sizes_.assign(n_fields_ * n, 0);
        live_.assign(n, true);

        std::size_t needed = 0; // the largest region the level takes
        for (std::size_t f = 0; f < n_fields_; ++f)
        {
            std::size_t at = 0;
            for (std::size_t p = 0; p < n; ++p)
            {
                std::size_t const size      = values(layouts[p], set.fields[f].qty);
                offsets_[p * n_fields_ + f] = at;
                sizes_[p * n_fields_ + f]   = size;
                at += aligned_(size);
            }
            needed = std::max(needed, at);
        }

        bool const grows = needed > capacity_;
        if (grows)
        {
            previous_          = std::move(memory_);
            previous_capacity_ = capacity_;
            capacity_          = needed;
            memory_            = Memory{};
            memory_.resize(capacity_ * n_fields_, /*copy=*/false);
        }
        return grows;
    }

    // a field's slice its patch's alloc_shape (untiled)
    template<typename Scalar, typename Layout>
    bool layout(SetSpec<Scalar> const& set, std::vector<Layout> const& layouts)
    {
        return layout(set, layouts, [](auto const& l, auto const q) {
            return mkn::kul::math::product(alloc_shape(l, q), std::size_t{1});
        });
    }

    // a slice per field at slot (unused) of these sizes, each its field's first gap large enough
    //  (the free space between and after the live slots): false, nothing placed, if a field's
    //  does not fit
    bool place(std::size_t const slot, std::vector<std::size_t> const& sizes)
    {
        std::vector<std::size_t> at(n_fields_);
        for (std::size_t f = 0; f < n_fields_; ++f)
            if (at[f] = first_fit_(f, aligned_(sizes[f])); at[f] == none)
                return false;
        reserve_(slot);
        for (std::size_t f = 0; f < n_fields_; ++f)
            offsets_[slot * n_fields_ + f] = at[f], sizes_[slot * n_fields_ + f] = sizes[f];
        live_[slot] = true;
        return true;
    }

    // the slot's slices free again
    void free(std::size_t const slot) { live_[slot] = false; }

    // every live slot's slices packed down (in each field's order) and the incoming after them,
    //  in this memory if they fit, else in memory grown to fit: the values moved (a move set's,
    //  the incoming's from from), nothing read meanwhile
    void pack(std::vector<Incoming> const& incoming)
    {
        for (auto const& in : incoming)
            reserve_(in.slot);

        std::size_t needed = 0;
        std::vector<std::vector<std::size_t>> order(n_fields_); // a field's live slots, in place
        for (std::size_t f = 0; f < n_fields_; ++f)
        {
            for (std::size_t s = 0; s < live_.size(); ++s)
                if (live_[s])
                    order[f].push_back(s);
            std::ranges::sort(order[f], {},
                              [&](auto const s) { return offsets_[s * n_fields_ + f]; });
            std::size_t at = 0;
            for (auto const s : order[f])
                at += aligned_(sizes_[s * n_fields_ + f]);
            for (auto const& in : incoming)
                at += aligned_(in.sizes[f]);
            needed = std::max(needed, at);
        }

        Memory grown;
        std::size_t const capacity = needed > capacity_ ? needed : capacity_;
        if (needed > capacity_)
            grown.resize(capacity * n_fields_, /*copy=*/false);
        double* const to_base = needed > capacity_ ? grown.data() : memory_.data();

        std::vector<damn::core::mem::SpanMove<double>> moves;
        auto const move = [&](double* const from, double* const to, std::size_t const n) {
            if (moves_ and n and from != to)
                moves.push_back({{from, n}, {to, n}});
        };
        for (std::size_t f = 0; f < n_fields_; ++f)
        {
            std::size_t at = 0;
            for (auto const s : order[f])
            {
                auto const i = s * n_fields_ + f;
                move(memory_.data() + f * capacity_ + offsets_[i], to_base + f * capacity + at,
                     sizes_[i]);
                offsets_[i] = at;
                at += aligned_(sizes_[i]);
            }
            for (auto const& in : incoming)
            {
                auto const i = in.slot * n_fields_ + f;
                if (!in.from.empty())
                    move(in.from[f].data, to_base + f * capacity + at, in.sizes[f]);
                offsets_[i] = at, sizes_[i] = in.sizes[f];
                at += aligned_(in.sizes[f]);
            }
        }
        for (auto const& in : incoming)
            live_[in.slot] = true;

        if (!moves.empty())
            damn::core::mem::SpanMoves<double, spec>{std::move(moves)}().join();
        if (needed > capacity_)
            memory_ = std::move(grown), capacity_ = capacity;
    }

    // the incoming's values (a move set's) to their slots' slices, placed already (place)
    void move_in(std::vector<Incoming> const& incoming)
    {
        if (!moves_)
            return;
        std::vector<damn::core::mem::SpanMove<double>> moves;
        for (auto const& in : incoming)
            if (!in.from.empty())
                for (std::size_t f = 0; f < n_fields_; ++f)
                    if (auto const to = slice(f, in.slot); to.size)
                        moves.push_back({{in.from[f].data, to.size}, {to.data, to.size}});
        if (!moves.empty())
            damn::core::mem::SpanMoves<double, spec>{std::move(moves)}().join();
    }

    // every field's values (padding too) set to 0: one fill, asynchronous on the device
    void zero() { damn::core::mem::fill_async<spec>(memory_.data(), memory_.size(), 0.); }

    // field f's slice at slot
    MKN_KUL_FN_SIG_RET Slice slice(std::size_t const f, std::size_t const slot)
    {
        auto const i = slot * n_fields_ + f;
        return {memory_.data() + f * capacity_ + offsets_[i], sizes_[i]};
    }

    // field f's region as far as the live slots reach (size()): the patches' slices and the space
    //  between them, for operations over the level's values
    MKN_KUL_FN_SIG_RET Slice region(std::size_t const f)
    {
        return {memory_.data() + f * capacity_, size()};
    }

    // values per field region: the furthest any live slot's slice reaches (in any field), and what
    //  a region holds without growing
    MKN_KUL_FN_SIG_RET std::size_t size() const
    {
        std::size_t end = 0;
        for (std::size_t s = 0; s < live_.size(); ++s)
            if (live_[s])
                for (std::size_t f = 0; f < n_fields_; ++f)
                {
                    auto const i = s * n_fields_ + f;
                    end          = std::max(end, offsets_[i] + aligned_(sizes_[i]));
                }
        return std::min(end, capacity_);
    }
    MKN_KUL_FN_SIG_RET std::size_t capacity() const { return capacity_; }
    MKN_KUL_FN_SIG_RET std::size_t fields() const { return n_fields_; }
    MKN_KUL_FN_SIG_RET std::size_t patches() const { return std::ranges::count(live_, true); }
    MKN_KUL_FN_SIG_RET bool live(std::size_t const slot) const
    {
        return slot < live_.size() and live_[slot];
    }

    // the memory before the last growth, until released: field f's region in it
    MKN_KUL_FN_SIG_RET Slice previous(std::size_t const f)
    {
        if (previous_.size() == 0)
            throw std::runtime_error("LevelArena: no previous memory");
        return {previous_.data() + f * previous_capacity_, previous_capacity_};
    }
    void release_previous()
    {
        previous_          = Memory{};
        previous_capacity_ = 0;
    }

private:
    // unset when grown (a regrid writes every value it needs); CPU: aligned for vectorised loops
    static constexpr damn::AllocationSpec spec{alloc_mode == damn::AllocatorMode::GPU_UNIFIED
                                                   ? damn::Allocators::device
                                                   : damn::Allocators::aligned,
                                               /*construct=*/false};
    using Memory = damn::Vector<double, spec>;

    static constexpr std::size_t none = std::numeric_limits<std::size_t>::max();

    static std::size_t aligned_(std::size_t const n) { return (n + align - 1) / align * align; }

    void reserve_(std::size_t const slot)
    {
        if (slot < live_.size())
            return;
        live_.resize(slot + 1, false);
        offsets_.resize(live_.size() * n_fields_, 0);
        sizes_.resize(live_.size() * n_fields_, 0);
    }

    // the lowest offset in field f's region with n values free from it, none if there is none
    MKN_KUL_FN_SIG_RET std::size_t first_fit_(std::size_t const f, std::size_t const n) const
    {
        std::vector<std::pair<std::size_t, std::size_t>> used; // offset, aligned size
        for (std::size_t s = 0; s < live_.size(); ++s)
            if (live_[s])
                used.emplace_back(offsets_[s * n_fields_ + f], aligned_(sizes_[s * n_fields_ + f]));
        std::ranges::sort(used);
        std::size_t at = 0;
        for (auto const& [o, size] : used)
        {
            if (o >= at + n)
                return at;
            at = std::max(at, o + size);
        }
        return capacity_ >= at + n ? at : none;
    }

    Memory memory_, previous_;
    std::size_t capacity_ = 0, previous_capacity_ = 0; // values per field region
    std::size_t n_fields_ = 0;
    bool moves_           = false;             // a move set: its values go where its patches go
    std::vector<std::size_t> offsets_, sizes_; // per slot, per field (from its region's start)
    std::vector<bool> live_;                   // per slot
};

} // namespace plamn::models

#endif // PLAMN_MODELS_LEVEL_ARENA_HPP
