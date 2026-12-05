#ifndef PLAMN_MODELS_PATCH_STORAGE_HPP
#define PLAMN_MODELS_PATCH_STORAGE_HPP

// a model's patch fields over the patch's slices of its level's sets (LevelSets), whatever the
//  model: doc/models/level_sets.md

#include "plamn/core/data/particles/particles_def.hpp"

#include "plamn/models/level_sets.hpp"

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
    using Sets_t = LevelSets<opts, Qty, Particles>;
    struct Binding
    {
        std::shared_ptr<Sets_t> sets;
        std::size_t index = 0;
    };

    // sets laid out on these patches' layouts (a level's local patches, in its order); pops: the
    //  particle populations
    static std::shared_ptr<Sets_t> make_sets(std::vector<SetSpec<Qty>> specs,
                                             std::vector<Layout_t> const& layouts,
                                             std::size_t const pops = 0)
    {
        auto sets = std::make_shared<Sets_t>(std::move(specs), pops);
        sets->layout(layouts);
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

    // storage made by store() over its field's slice on the patch bound by binding, where the
    //  sets lay it out now (they moved its values): in place, its address kept (grid tables)
    static void restore(Storage_t& storage, Binding const& binding, Layout_t const& layout,
                        std::string const& field)
        requires(tiled)
    {
        auto const slice = binding.sets->slice(field, binding.index);
        auto const name  = storage.name();
        auto const qty   = storage.physicalQuantity();
        // std::addressof: the grid's operator& gives its field's address
        std::destroy_at(std::addressof(storage));
        std::construct_at(std::addressof(storage), name, layout, qty,
                          typename Grid_t::Memory{slice.data, slice.size});
    }
    static void restore(Storage_t& storage, Binding const& binding, Layout_t const&,
                        std::string const& field)
        requires(!tiled)
    {
        storage.setData(binding.sets->slice(field, binding.index).data);
    }

    // a level's patches after a regrid (patches: its unique_ptrs): the slots of its sets no
    //  patch is at any more freed (the dropped patches', their slices read by the regrid until
    //  now), the patches made apart (their sets did not fit) taken in, their values and
    //  particles with them (packed if they do not fit the free space), every patch then bound
    //  where its slices are (doc/models/level_sets.md)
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

        bool moved = false;
        for (auto const& first : patches)
            if (auto const apart = first->binding_.sets; apart != sets)
            {
                std::vector<std::size_t> from;
                std::vector<Binding*> bound;
                for (auto& patch : patches)
                    if (patch->binding_.sets == apart)
                    {
                        from.push_back(patch->binding_.index);
                        bound.push_back(&patch->binding_);
                    }
                auto const slots = sets->take(*apart, from);
                for (std::size_t i = 0; i < slots.size(); ++i)
                    *bound[i] = Binding{sets, slots[i]};
                moved = true;
            }
        if (moved)
            for (auto& patch : patches)
                patch->bind();
    }
};

} // namespace plamn::models

#endif // PLAMN_MODELS_PATCH_STORAGE_HPP
