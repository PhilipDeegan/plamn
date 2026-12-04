#ifndef PLAMN_MODELS_LEVEL_TRANSFORM_HPP
#define PLAMN_MODELS_LEVEL_TRANSFORM_HPP

// field transformers (core/numerics/field_transform.hpp) over a level's sets: every patch's every
//  tile (untiled: the patch) one region, its operands' views made from their centerings' layouts
//  (LevelSets::spans), no patch's views: doc/models/level_sets.md

#include "plamn/core/data/field/field.hpp"
#include "plamn/core/data/field/level_fields.hpp"
#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/data/tensorfield/tensorfield.hpp"
#include "plamn/core/numerics/field_transform.hpp"

#include "mkn/kul/span.hpp"

#include <array>
#include <cstddef>
#include <format>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace plamn::models::level_transform
{
// an operand: a field of the sets by its name, a vector's components name_x, name_y, name_z
struct Scalar
{
    std::string name;
};
struct Vector
{
    std::string name;
};

namespace detail
{
    template<typename Sets>
    using View_t = core::basic::Field<core::FieldOpts<typename Sets::Scalar_t, double>{
        Sets::dimension, Sets::alloc_mode}>;

    // a field resolved once per run: its values as its centering's layout, its quantity
    template<typename Sets>
    struct Field
    {
        Sets::Spans spans;
        Sets::Scalar_t qty;
        Sets::Centering centering;

        Field(Sets& sets, std::string const& name)
            : spans{sets.spans(name)}
            , qty{sets.specs()[sets.where(name).set].fields[sets.where(name).field].qty}
            , centering{core::centering<Sets::dimension>(qty)}
        {
        }

        // its view on the patch at slot's tile t, of that tile's layout
        auto view(Sets const& sets, std::size_t const slot, std::size_t const t,
                  auto const& layout) const
        {
            auto const span = spans.at(sets.node(slot, centering), t);
            return View_t<Sets>{qty, span.data(), alloc_shape(layout, qty)};
        }
    };

    template<typename Sets>
    auto resolve(Sets& sets, Scalar const& s)
    {
        return Field<Sets>{sets, s.name};
    }
    template<typename Sets>
    auto resolve(Sets& sets, Vector const& v)
    {
        return std::array{Field<Sets>{sets, v.name + "_x"}, Field<Sets>{sets, v.name + "_y"},
                          Field<Sets>{sets, v.name + "_z"}};
    }

    template<typename Sets>
    auto view(Sets const& sets, Field<Sets> const& f, std::size_t const slot, std::size_t const t,
              auto const& layout)
    {
        return f.view(sets, slot, t, layout);
    }
    template<typename Sets>
    auto view(Sets const& sets, std::array<Field<Sets>, 3> const& v, std::size_t const slot,
              std::size_t const t, auto const& layout)
    {
        using Component_t = View_t<Sets>;
        return core::basic::TensorField<Component_t, 1>{
            std::array{v[0].view(sets, slot, t, layout), v[1].view(sets, slot, t, layout),
                       v[2].view(sets, slot, t, layout)}};
    }

    // what t's item is on a tile of these fields
    template<typename T, typename Sets, typename Layout, typename... Fields>
    using item_t = decltype(std::declval<T const&>().item(std::declval<Layout const&>(),
                                                          view(std::declval<Sets const&>(),
                                                               std::declval<Fields const&>(), 0, 0,
                                                               std::declval<Layout const&>())...));

    // a tile's layout: the patch's over the tile's cells (untiled: the patch's)
    template<typename Sets>
    auto tile_layout(auto const& patch_layout, auto const& box)
    {
        if constexpr (Sets::tiled)
            return core::sub_layout(patch_layout, box);
        else
            return patch_layout;
    }
} // namespace detail

// t over every tile of every patch of the level's sets, operands its fields (Scalar, Vector) in
//  its item's order; layout_of(slot): the patch at slot's layout, null for a slot that is not the
//  level's patch. Device memory: one launch for the level; host memory: the items in turn
template<typename T, typename Sets>
void on_sets(T const& t, Sets& sets, auto&& layout_of, auto const&... operands)
{
    auto const fields = std::make_tuple(detail::resolve(sets, operands)...);
    using Layout_t    = std::remove_cvref_t<decltype(*layout_of(std::size_t{0}))>;
    using Item_t = detail::item_t<T, Sets, Layout_t, decltype(detail::resolve(sets, operands))...>;
    auto& items  = core::field_transform::item_list<Sets::alloc_mode, Item_t>();
    items.clear();
    for (std::size_t slot = 0; slot < sets.slots(); ++slot)
    {
        auto const* const patch_layout = layout_of(slot);
        if (!patch_layout)
            continue;
        auto const& tiles = sets.tiles(slot);
        for (std::size_t i = 0; i < tiles.size(); ++i)
        {
            auto const layout = detail::tile_layout<Sets>(*patch_layout, tiles[i]);
            std::apply(
                [&](auto const&... f) {
                    items.push_back(t.item(layout, detail::view(sets, f, slot, i, layout)...));
                },
                fields);
        }
    }
    core::field_transform::run<Sets::alloc_mode>(t, items);
}

namespace detail
{
    // a patch's view as an operand: a vector's (components [0..2]) or a scalar's
    template<typename View>
    using operand_t = std::conditional_t<requires(View& v) { v[0].name(); }, Vector, Scalar>;

    // a field the patch has no view of, by its set field name
    Scalar operand(auto const&, Scalar const& field)
    {
        return field;
    }
    auto operand(auto const& patch, auto const& view)
    {
        if constexpr (std::is_same_v<operand_t<std::remove_cvref_t<decltype(view)>>, Vector>)
            return Vector{patch.vector_field(view)};
        else
            return Scalar{patch.set_field(view.name())};
    }

    template<typename Tuple>
    struct operands;

    template<typename... Views>
    struct operands<std::tuple<Views...>>
    {
        using type = std::tuple<operand_t<std::remove_cvref_t<Views>>...>;
    };
} // namespace detail

// t over every tile of a level's patches, fields_of(patch) their fields as
//  field_transform::on_level's (a tuple of references, or Scalar{set field}: the same fields on
//  every patch): their sets' fields by name, the views made from the sets' layouts; per sets
//  (one, but a regrid's patches made apart until settled)
template<typename Patch, typename T>
void on_level(T const& t, auto& level, auto&& fields_of)
{
    using Sets_t   = Patch::Sets_t;
    using Layouts  = std::vector<typename Patch::Layout_t const*>; // by slot
    using Operands = detail::operands<decltype(fields_of(std::declval<Patch&>()))>::type;
    std::vector<std::pair<Sets_t*, Layouts>> by_sets;
    std::optional<Operands> operands;
    level.per_patch([&](auto& patch) {
        if (!operands)
            operands.emplace(std::apply(
                [&](auto&&... view) { return Operands{detail::operand(patch, view)...}; },
                fields_of(patch)));
        auto* const sets = patch.binding_.sets.get();
        auto it          = std::ranges::find(by_sets, sets, &std::pair<Sets_t*, Layouts>::first);
        if (it == by_sets.end())
            it = by_sets.insert(by_sets.end(), {sets, Layouts(sets->slots(), nullptr)});
        it->second[patch.binding_.index] = &patch.layout;
    });
    for (auto& [sets, layouts] : by_sets)
        std::apply(
            [&](auto const&... op) {
                on_sets(t, *sets, [&](std::size_t const slot) { return layouts[slot]; }, op...);
            },
            *operands);
}

// fn(patch, region) once per sets object of the level: patch, one of its (for the views' names,
//  every patch's alike), region(view) the sets' region of the view's field as LevelFields (one
//  buffer: the capacity, the free space between patches included, as no patch reads it)
template<typename Patch>
void per_sets(auto& level, auto const& fn)
{
    using Sets_t = Patch::Sets_t;
    std::vector<std::pair<Sets_t*, Patch*>> sets;
    level.per_patch([&](auto& patch) {
        auto* const s = patch.binding_.sets.get();
        if (std::ranges::find(sets, s, &std::pair<Sets_t*, Patch*>::first) == sets.end())
            sets.emplace_back(s, &patch);
    });
    for (auto const& [s, patch] : sets)
        fn(*patch, [s, patch](auto const& view) {
            auto const r = s->region(patch->set_field(view.name()));
            core::LevelFields<Sets_t::alloc_mode> fields;
            mkn::kul::Span<double> span{r.data, r.size};
            fields.add(span);
            return fields;
        });
}

// op(values...) at every index of fields_of(patch)'s regions (a tuple of scalar views, one
//  centering: the same layout, their regions zipped), the first written: an elementwise
//  operation over the level's values, one buffer a field (LevelFields: one launch on the
//  device)
template<typename Patch>
void on_regions(auto& level, auto&& fields_of, auto const op)
{
    per_sets<Patch>(level, [&](Patch& patch, auto const& region) {
        std::apply(
            [&](auto const& out, auto const&... in) {
                auto const& sets   = *patch.binding_.sets;
                auto const centred = [&](auto const& view) {
                    return sets.where(patch.set_field(view.name())).centering;
                };
                if (((centred(in) != centred(out)) or ...))
                    throw std::runtime_error("level_transform::on_regions: " + out.name()
                                             + "'s operands not centered alike");
                region(out).transform(op, region(in)...);
            },
            fields_of(patch));
    });
}

} // namespace plamn::models::level_transform

#endif // PLAMN_MODELS_LEVEL_TRANSFORM_HPP
