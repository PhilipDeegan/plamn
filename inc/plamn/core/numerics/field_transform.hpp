#ifndef PLAMN_CORE_NUMERICS_FIELD_TRANSFORM_HPP
#define PLAMN_CORE_NUMERICS_FIELD_TRANSFORM_HPP

// where field transformers run (field_transform::on_patch / on_tile / on_level). A transformer
// gives what
//  one region needs (t.item(layout, views...): plain views, derived operands, a box per
//  component) and its point operation (t.kernel(run): run(k), k(item, component, point) device
//  copyable); the regions (a patch, or each tile of a tiled one) and how they run (host loops, or
//  one device launch for a patch or a whole level) are decided here only

#include "plamn/core/data/field/field_tiles.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/kernels/region_chunks.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/memory/allocators.hpp"

#include <cstddef>
#include <format>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace plamn::core
{
template<typename NdArrayImpl, typename PhysicalQuantity>
class Grid;

namespace field_transform
{
    template<typename F>
    bool constexpr tiled_v
        = is_field_tile_set_v<std::remove_cvref_t<F>> or has_tiled_field_type_c<F>;

    template<typename F>
    auto constexpr alloc_mode_of()
    {
        using F_t = std::remove_cvref_t<F>;
        if constexpr (requires { F_t::alloc_mode; })
            return F_t::alloc_mode;
        else
            return F_t::field_type::alloc_mode;
    }

    // an untiled field is one region, a tiled one a region per tile
    template<typename F>
    std::size_t regions(F const& f)
    {
        if constexpr (tiled_v<F>)
            return tile_count(f);
        else
            return 1;
    }

    template<typename F>
    auto const& region_layout(auto const& layout, F const& f, std::size_t const ti)
    {
        if constexpr (tiled_v<F>)
            return tile_layout(f, ti);
        else
            return layout;
    }

    // an owning grid: its field view (*grid) carries the quantity, its array base does not
    template<typename T>
    struct is_grid : std::false_type
    {
    };
    template<typename Array, typename Qty>
    struct is_grid<Grid<Array, Qty>> : std::true_type
    {
    };
    template<typename F>
    concept grid_c = is_grid<std::remove_cvref_t<F>>::value;

    template<typename F>
    auto region_view(F&& f, std::size_t const ti)
    {
        if constexpr (tiled_v<F>)
            return tile_at(std::forward<F>(f), ti);
        else if constexpr (grid_c<F>)
            return untiled_view(*f);
        else
            return untiled_view(std::forward<F>(f));
    }

    // the layout a region's item holds: a tiled field's tile layout, not the one passed in
    template<typename T, typename Layout, typename F0, typename... F>
    using item_t = decltype(std::declval<T const&>().item(
        region_layout(std::declval<Layout const&>(), std::declval<F0&>(), 0),
        region_view(std::declval<F0&>(), 0), region_view(std::declval<F&>(), 0)...));

    // item_t of a tuple of field references (on_level's fields_of)
    template<typename T, typename Layout, typename Tuple>
    struct tuple_item;

    template<typename T, typename Layout, typename F0, typename... F>
    struct tuple_item<T, Layout, std::tuple<F0, F...>>
    {
        using type = item_t<T, Layout, std::remove_reference_t<F0>, std::remove_reference_t<F>...>;
    };

    // GPU_UNIFIED without a device (mkn.gpu's CPU backend) is host memory: the host loops
    template<auto alloc>
    bool constexpr on_device_v = DAMN_HAVE_GPU and alloc == damn::AllocatorMode::GPU_UNIFIED;

#if DAMN_HAVE_GPU
    template<auto alloc, typename Item>
    using item_list_t
        = std::conditional_t<on_device_v<alloc>, damn::core::gpu::Vec_t<Item>, std::vector<Item>>;
#else
    template<auto, typename Item>
    using item_list_t = std::vector<Item>;
#endif

    // the thread's list for this item type, kept between runs: no allocation once warm
    template<auto alloc, typename Item>
    auto& item_list()
    {
        static thread_local item_list_t<alloc, Item> items;
        return items;
    }

    // a patch's regions' items appended, the first field deciding the regions
    template<typename T, typename Layout, typename F0, typename... F>
    void append_items(T const& t, Layout const& layout, auto& items, F0&& f0, F&&... fields)
    {
        for (std::size_t ti = 0; ti < regions(f0); ++ti)
            items.push_back(t.item(region_layout(layout, f0, ti), region_view(f0, ti),
                                   region_view(fields, ti)...));
    }

    // every item's every component box: host loops, or one device launch
    template<auto alloc, typename T>
    void run(T const& t, auto& items)
    {
        t.kernel([&](auto const k) {
            if constexpr (on_device_v<alloc>)
                damn::core::run_region_chunks(
                    items,
                    [=] DAMN_ALL(auto& item, auto const c, auto const& ijk) { k(item, c, ijk); });
            else
                for (auto& item : items)
                    for (std::size_t c = 0; c < item.boxes.size(); ++c)
                        damn::core::for_each_point(item.boxes[c],
                                                   [&](auto const& ijk) { k(item, c, ijk); });
        });
    }
    // t over one patch: its every region, the first field deciding the regions
    template<typename T, typename Layout, typename F0, typename... F>
    void on_patch(T const& t, Layout const& layout, F0&& f0, F&&... fields)
    {
        auto constexpr alloc = alloc_mode_of<F0>();
        auto& items          = item_list<
            alloc, item_t<T, Layout, std::remove_reference_t<F0>, std::remove_reference_t<F>...>>();
        items.clear();
        append_items(t, layout, items, f0, fields...);
        run<alloc>(t, items);
    }

    // t over tile ti of tiled fields (a tile per thread: the caller's)
    template<typename T, typename F0, typename... F>
    void on_tile(T const& t, std::size_t const ti, F0&& f0, F&&... fields)
    {
        auto constexpr alloc = alloc_mode_of<F0>();
        using Layout         = std::decay_t<decltype(tile_layout(f0, 0))>;
        auto& items          = item_list<
            alloc, item_t<T, Layout, std::remove_reference_t<F0>, std::remove_reference_t<F>...>>();
        items.clear();
        items.push_back(
            t.item(tile_layout(f0, ti), region_view(f0, ti), region_view(fields, ti)...));
        run<alloc>(t, items);
    }

    // t over every patch of a level, fields_of(patch) its fields (a tuple of references): device
    //  memory one launch for the level, host memory a patch per thread. fields_of only selects:
    //  a transform inside it would clear the thread's item list the level's launch is collecting
    template<typename Patch, typename T>
    void on_level(T const& t, auto& level, auto&& fields_of)
    {
        using Fields_t = decltype(fields_of(std::declval<Patch&>()));
        auto constexpr alloc
            = alloc_mode_of<std::tuple_element_t<0, std::remove_cvref_t<Fields_t>>>();
        if constexpr (on_device_v<alloc>)
        {
            using Item_t = typename tuple_item<T, typename Patch::Layout_t,
                                               std::remove_cvref_t<Fields_t>>::type;
            auto& items  = item_list<alloc, Item_t>();
            items.clear();
            level.per_patch([&](auto& patch) {
                std::apply([&](auto&&... f) { append_items(t, patch.layout, items, f...); },
                           fields_of(patch));
            });
            run<alloc>(t, items);
        }
        else
            level.per_patch_threaded([&](auto& patch) {
                std::apply([&](auto&&... f) { on_patch(t, patch.layout, f...); }, fields_of(patch));
            });
    }

} // namespace field_transform
} // namespace plamn::core

#endif /* PLAMN_CORE_NUMERICS_FIELD_TRANSFORM_HPP */
