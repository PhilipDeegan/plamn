#ifndef PLAMN_MODELS_LEVEL_ARENA_HPP
#define PLAMN_MODELS_LEVEL_ARENA_HPP

// one set's memory on a level: a region per field, each the level's capacity, every local
//  patch's slice of it in order: doc/models/level_sets.md

#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/operators.hpp"
#include "damn/core/vector.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/math.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <stdexcept>
#include <utility>
#include <vector>

namespace plamn::models
{
template<typename Scalar>
struct SetSpec;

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

    // the set laid out on the level's local patches (their layouts, in the level's order), a
    //  field's slice values(layout, qty) long: true if it grew, the old memory then kept
    //  (previous()) until release_previous(), for a caller moving values from it; values in place
    //  are left as they were, not set
    template<typename Scalar, typename Layout>
    bool layout(SetSpec<Scalar> const& set, std::vector<Layout> const& layouts, auto&& values)
    {
        n_fields_  = set.fields.size();
        n_patches_ = layouts.size();
        offsets_.assign(n_fields_ * n_patches_, 0);
        sizes_.assign(n_fields_ * n_patches_, 0);

        std::size_t needed = 0; // the largest region the level takes
        for (std::size_t f = 0; f < n_fields_; ++f)
        {
            std::size_t at = 0;
            for (std::size_t p = 0; p < n_patches_; ++p)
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

    // every field's values (padding too) set to 0: one fill, asynchronous on the device
    void zero() { damn::core::mem::fill_async<spec>(memory_.data(), memory_.size(), 0.); }

    // field f's slice on local patch p
    MKN_KUL_FN_SIG_RET Slice slice(std::size_t const f, std::size_t const p)
    {
        auto const i = p * n_fields_ + f;
        return {memory_.data() + f * capacity_ + offsets_[i], sizes_[i]};
    }

    // field f's whole region (its capacity: the patches' slices and the padding between them)
    MKN_KUL_FN_SIG_RET Slice region(std::size_t const f)
    {
        return {memory_.data() + f * capacity_, capacity_};
    }

    MKN_KUL_FN_SIG_RET std::size_t capacity() const { return capacity_; }
    MKN_KUL_FN_SIG_RET std::size_t fields() const { return n_fields_; }
    MKN_KUL_FN_SIG_RET std::size_t patches() const { return n_patches_; }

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

    static std::size_t aligned_(std::size_t const n) { return (n + align - 1) / align * align; }

    Memory memory_, previous_;
    std::size_t capacity_ = 0, previous_capacity_ = 0; // values per field region
    std::size_t n_fields_ = 0, n_patches_ = 0;
    std::vector<std::size_t> offsets_, sizes_; // per patch, per field (from its region's start)
};

} // namespace plamn::models

#endif // PLAMN_MODELS_LEVEL_ARENA_HPP
