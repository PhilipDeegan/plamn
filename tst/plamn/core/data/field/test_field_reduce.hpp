#ifndef PLAMN_TST_CORE_DATA_FIELD_TEST_FIELD_REDUCE_HPP
#define PLAMN_TST_CORE_DATA_FIELD_TEST_FIELD_REDUCE_HPP

// tests' tile set <-> untiled grid copies and sums: a tiled field's values as one patch's

#include "damn/core/data/grid/box_copies.hpp"
#include "damn/core/data/grid/field.hpp"
#include "damn/core/data/grid/field_tiles.hpp"
#include "damn/core/data/grid/grid.hpp"
#include "damn/core/data/grid/grid_tiles.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"

#include "mkn/kul/equality.hpp"

#include <cassert>
#include <cmath>
#include <cstring>

namespace plamn::core
{

template<typename Tiles>
auto patch_layout_of(Tiles const& tiles)
{
    return sub_layout(tiles[0].layout(), tiles.box());
}

template<typename TiledField>
bool no_nans(TiledField const& field)
    requires(damn::core::is_field_tile_set_v<TiledField>)
{
    for (auto const& tile : field())
        for (auto const& v : tile())
            if (std::isnan(v))
                return false;
    return true;
}
template<typename Field>
bool no_nans(Field const& field)
    requires(not damn::core::is_field_tile_set_v<Field>)
{
    for (auto const& v : field)
        if (std::isnan(v))
            return false;
    return true;
}

// each point of the patch from the tile owning it (border tiles: out to the patch ghost box)
template<typename Grid_t, typename Tiles>
auto& reduce_single_(Tiles const& tiles, Grid_t& grid)
{
    auto const pq           = tiles.physicalQuantity();
    auto const patch_layout = patch_layout_of(tiles);
    auto const patch_box    = patch_layout.cells;
    auto const ghost_box    = centered_ghost_box(patch_layout, pq);
    auto const expander     = damn::core::BoxExpander{ghost_box, patch_box};

    grid.reshape(tiles.shape());
    grid.zero();
    for (auto const& tile : tiles())
    {
        auto const tile_gb              = centered_ghost_box(tile.layout(), pq);
        auto const is_border            = *(tile_gb * patch_box) != tile_gb;
        decltype(tile_gb) const& tile_b = *tile;
        damn::core::for_each_point(is_border ? expander(tile_b) : tile_b, [&](auto const& bix) {
            grid((bix - ghost_box.lower).as_unsigned())
                = tile()((bix - tile_gb.lower).as_unsigned());
        });
    }
    return grid;
}

// every tile's every point (ghosts too) from the patch's
template<typename Tiles, typename Field_t>
void copy_fields(Tiles& dst, Field_t const& src)
    requires(damn::core::is_field_tile_set_v<Tiles>
             and not damn::core::is_field_tile_set_v<Field_t>)
{
    auto const pq       = dst.physicalQuantity();
    auto const patch_gb = centered_ghost_box(patch_layout_of(dst), pq);
    for (auto& tile : dst())
    {
        auto const tile_gb = centered_ghost_box(tile.layout(), pq);
        damn::core::for_each_point(tile_gb, [&](auto const& bix) {
            tile()((bix - tile_gb.lower).as_unsigned()) = src((bix - patch_gb.lower).as_unsigned());
        });
    }
}
template<typename Field_t, typename Tiles>
void copy_fields(Field_t& dst, Tiles const& src)
    requires(not damn::core::is_field_tile_set_v<Field_t>
             and damn::core::is_field_tile_set_v<Tiles>)
{
    reduce_single_(src, dst);
}
template<typename Field0, typename Field1>
void copy_fields(Field0& dst, Field1 const& src)
    requires(not damn::core::is_field_tile_set_v<Field0>
             and not damn::core::is_field_tile_set_v<Field1>)
{
    std::memcpy(dst.data(), src.data(), src.size() * sizeof(typename Field0::value_type));
}

template<typename Dst, typename Src>
auto& reduce_single(Dst& dst, Src const& src)
{
    copy_fields(dst, src);
    return dst;
}

template<typename Tiles>
auto reduce_single(Tiles const& input)
    requires(damn::core::is_field_tile_set_v<Tiles>)
{
    typename Tiles::grid_type grid{input.name(), input.physicalQuantity(), input.shape()};
    reduce_single(grid, input);
    return grid;
}
template<typename Field_t>
auto& reduce_single(Field_t const& input)
    requires(!damn::core::is_field_tile_set_v<Field_t>)
{
    return input;
}

// the tiles' every point summed into the patch's (overlapping ghosts add up)
template<typename Dst, typename Src>
auto& reduce_into(Dst& dst, Src const& src)
{
    if constexpr (damn::core::is_field_tile_set_v<Src>)
    {
        auto const pq       = src.physicalQuantity();
        auto const patch_gb = centered_ghost_box(patch_layout_of(src), pq);
        dst.reshape(src.shape());
        dst.zero();
        for (auto const& tile : src())
        {
            auto const tile_gb = centered_ghost_box(tile.layout(), pq);
            damn::core::for_each_point(tile_gb, [&](auto const& bix) {
                dst((bix - patch_gb.lower).as_unsigned())
                    += tile()((bix - tile_gb.lower).as_unsigned());
            });
        }
    }
    else
        copy_fields(dst, src);
    return dst;
}

template<typename Tiles>
auto reduce(Tiles const& input)
    requires(damn::core::is_field_tile_set_v<Tiles>)
{
    typename Tiles::grid_type grid{input.name(), input.physicalQuantity(), input.shape()};
    reduce_into(grid, input);
    return grid;
}
template<typename Field_t>
auto& reduce(Field_t const& input)
    requires(!damn::core::is_field_tile_set_v<Field_t>)
{
    assert(no_nans(input));
    return input;
}

} // namespace plamn::core

#endif /* PLAMN_TST_CORE_DATA_FIELD_TEST_FIELD_REDUCE_HPP */
