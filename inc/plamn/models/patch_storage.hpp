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
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::models
{
template<typename Scalar>
struct SetSpec;

// Types: a model's types (core::PLAMN_Types<opts>::Hybrid, ::MHD), Qty its scalar quantities,
//  Particles its particle arrays' type (void: none)
template<auto opts, typename Types, typename Qty, typename Particles = void>
struct PatchStorage
{
    using Layout_t = Types::Layout_t;
    using Grid_t   = Types::Grid_t;
    using Field_t  = Types::Field_t;

    // a field's storage, over its slice: a view (untiled), a tile set over it (tiled: its tiles
    //  one after another in the slice)
    static constexpr bool tiled = core::tiles_fields(opts.layout_mode);
    using Storage_t             = std::conditional_t<tiled, Grid_t, Field_t>;

    // the level's sets a patch is laid out in (its particle arrays too), and its place there
    using Sets_t = LevelSets<opts.alloc_mode, Qty, Particles>;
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

    // sets laid out on these patches' layouts (a level's local patches, in its order); pops: the
    //  particle populations
    static std::shared_ptr<Sets_t> make_sets(std::vector<SetSpec<Qty>> specs,
                                             std::vector<Layout_t> const& layouts,
                                             std::size_t const pops = 0)
    {
        auto sets = std::make_shared<Sets_t>(std::move(specs), pops);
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

    // a level's patches after a regrid (patches: its unique_ptrs): the slots of its sets no
    //  patch is at any more freed (the dropped patches', their slices read by the regrid until
    //  now). A patch made apart (its sets did not fit) stays there: a bound patch's slices do not
    //  move, its views point at them (doc/models/level_sets.md)
    static void settle(auto& patches, std::shared_ptr<Sets_t> const& sets)
    {
        if (!sets)
            return;
        std::vector<bool> kept(sets->slots(), false);
        for (auto const& patch : patches)
            if (patch->binding_.sets == sets)
                kept[patch->binding_.index] = true;
        for (std::size_t slot = 0; slot < kept.size(); ++slot)
            if (sets->used(slot) and !kept[slot])
                sets->free(slot);
    }
};

} // namespace plamn::models

#endif // PLAMN_MODELS_PATCH_STORAGE_HPP
