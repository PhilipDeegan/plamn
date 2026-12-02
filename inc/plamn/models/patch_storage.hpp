#ifndef PLAMN_MODELS_PATCH_STORAGE_HPP
#define PLAMN_MODELS_PATCH_STORAGE_HPP

// a model's patch fields over the patch's slices of its level's sets (LevelSets), whatever the
//  model: doc/models/level_sets.md

#include "plamn/core/data/particles/particles_def.hpp"

#include "plamn/models/level_sets.hpp"

#include "mkn/kul/math.hpp"

#include <cstddef>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::models
{
template<typename Scalar>
struct SetSpec;

// Types: a model's types (core::PLAMN_Types<opts>::Hybrid, ::MHD), Qty its scalar quantities
template<auto opts, typename Types, typename Qty>
struct PatchStorage
{
    using Layout_t = Types::Layout_t;
    using Grid_t   = Types::Grid_t;
    using Field_t  = Types::Field_t;

    // a field's storage, over its slice: a view (untiled), a tile set over it (tiled: its tiles
    //  one after another in the slice)
    static constexpr bool tiled = core::tiles_fields(opts.layout_mode);
    using Storage_t             = std::conditional_t<tiled, Grid_t, Field_t>;

    // the level's sets a patch is laid out in, and its place there
    using Sets_t = LevelSets<opts.alloc_mode, Qty>;
    struct Binding
    {
        std::shared_ptr<Sets_t> sets;
        std::size_t index = 0;
    };

    // the values of a field's slice on a patch of layout
    static std::size_t slice_values(Layout_t const& layout, Qty const qty)
        requires(tiled)
    {
        return Grid_t::values(layout, qty);
    }
    static std::size_t slice_values(Layout_t const& layout, Qty const qty)
        requires(!tiled)
    {
        return mkn::kul::math::product(alloc_shape(layout, qty), std::size_t{1});
    }

    // sets laid out on these patches' layouts (a level's local patches, in its order)
    static std::shared_ptr<Sets_t> make_sets(std::vector<SetSpec<Qty>> specs,
                                             std::vector<Layout_t> const& layouts)
    {
        auto sets = std::make_shared<Sets_t>(std::move(specs));
        sets->layout(layouts, [](auto const& l, auto const q) { return slice_values(l, q); });
        return sets;
    }

    // the set's field named field on the patch bound by binding, its storage named view_name (a
    //  view's own name, as setBuffer checks)
    static Storage_t store(Binding const& binding, Layout_t const& layout, std::string const& field,
                           std::string const& view_name, Qty const qty)
        requires(tiled)
    {
        auto const slice = binding.sets->slice(field, binding.index);
        return Storage_t{view_name, layout, qty, typename Grid_t::Memory{slice.data, slice.size}};
    }
    static Storage_t store(Binding const& binding, Layout_t const& layout, std::string const& field,
                           std::string const& view_name, Qty const qty)
        requires(!tiled)
    {
        auto const slice = binding.sets->slice(field, binding.index);
        return Storage_t{view_name, qty, slice.data, alloc_shape(layout, qty)};
    }

    // where a storage's values start: its slice's first value (a tile set's: its first tile's)
    static double* values_(Storage_t& storage)
        requires(tiled)
    {
        return storage.super()[0]().data();
    }
    static double* values_(Storage_t& storage)
        requires(!tiled)
    {
        return storage.data();
    }

    // a storage over the same values elsewhere (its slice moved)
    static void repoint(Storage_t& storage, double* const data)
        requires(tiled)
    {
        storage.repoint(data);
    }
    static void repoint(Storage_t& storage, double* const data)
        requires(!tiled)
    {
        storage = Storage_t{storage.name(), storage.physicalQuantity(), data, storage.shape()};
    }

    // a level's patches after a regrid (patches: its unique_ptrs) in its sets: the slots no patch
    //  has freed, the patches made apart (in apart: they did not fit) taken in
    //  (LevelSets::take), each patch moved re-pointed. No sets (the level had no local patch) or
    //  none left: apart stays the level's
    static void settle(auto& patches, std::shared_ptr<Sets_t> const& sets,
                       std::shared_ptr<Sets_t> const& apart)
    {
        if (!sets)
            return;
        std::vector<bool> kept(sets->slots(), false);
        bool any = false;
        for (auto const& patch : patches)
            if (patch->binding_.sets == sets)
                kept[patch->binding_.index] = any = true;
        for (std::size_t slot = 0; slot < kept.size(); ++slot)
            if (sets->used(slot) and !kept[slot])
                sets->free(slot);
        if (!apart or !any)
            return;

        std::vector<std::size_t> from; // apart's slots, the patches in order
        std::vector<std::vector<Slice>> before;
        for (auto const& patch : patches)
        {
            auto const& b = patch->binding_;
            if (b.sets == apart)
                from.push_back(b.index);
            before.push_back(b.sets == sets or b.sets == apart ? slices_(*b.sets, b.index)
                                                               : std::vector<Slice>{});
        }
        if (from.empty())
            return;
        auto const slots = sets->take(*apart, from);

        std::size_t i = 0, k = 0;
        for (auto const& patch : patches)
        {
            auto& b = patch->binding_;
            if (b.sets == apart)
                b = Binding{sets, slots[k++]};
            if (!before[i].empty())
                rebase_(*patch, before[i], slices_(*sets, b.index));
            ++i;
        }
    }

private:
    using Slice = Sets_t::Slice;

    // every field's slice of the patch at slot, set after set
    static std::vector<Slice> slices_(Sets_t& sets, std::size_t const slot)
    {
        std::vector<Slice> out;
        for (std::size_t s = 0; s < sets.specs().size(); ++s)
            for (std::size_t f = 0; f < sets.arena(s).fields(); ++f)
                out.push_back(sets.arena(s).slice(f, slot));
        return out;
    }

    // the patch's storages from their slices before to the same ones after
    static void rebase_(auto& patch, std::vector<Slice> const& before,
                        std::vector<Slice> const& after)
    {
        bool moved = false;
        for (std::size_t j = 0; j < before.size(); ++j)
            moved = moved or before[j].data != after[j].data;
        if (!moved)
            return;
        std::vector<bool> found(before.size(), false);
        patch.for_each_grid([&](Storage_t& storage) {
            double* const data = values_(storage);
            for (std::size_t j = 0; j < before.size(); ++j)
                if (before[j].size and data >= before[j].data
                    and data < before[j].data + before[j].size)
                {
                    found[j] = true;
                    return repoint(storage, after[j].data + (data - before[j].data));
                }
        });
        // a slice no storage was found over: a grid for_each_grid misses, left where it was
        for (std::size_t j = 0; j < before.size(); ++j)
            if (before[j].size and !found[j])
                throw std::logic_error(
                    "PatchStorage::settle: a slice no grid of the patch is over");
    }
};

} // namespace plamn::models

#endif // PLAMN_MODELS_PATCH_STORAGE_HPP
