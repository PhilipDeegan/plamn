#ifndef PLAMN_MODELS_TILE_PADDING_HPP
#define PLAMN_MODELS_TILE_PADDING_HPP

// how a tile's values sit in its patch's slice of a field: a proof of concept of damn #110's
//  padding strategies (NoPadding, AlignedPadding, YeePadding), chosen per tile at run time, to
//  find the API damn should have: doc/models/tile_padding.md

#include "plamn/core/data/grid/layout.hpp"
#include "plamn/core/models/quantities/quantity.hpp"

#include "damn/core/geometry/box.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace plamn::models
{
// the strategies combine: all off is NoPadding (packed)
struct TilePadding
{
    // the tile's first value on a multiple of this many values (AlignedPadding; 1: packed)
    std::uint32_t align = 1;
    // dual directions as long as primal ones, but the outermost, which nothing strides over
    //  (YeePadding): every centering's rows and planes the same pitch, so fields of different
    //  centerings keep their relative alignment row after row
    bool yee = false;
    // the innermost direction (the rows) padded to a multiple of this many values (1: none)
    std::uint32_t row_align = 1;

    MKN_KUL_FN_SIG_RET constexpr bool operator==(TilePadding const&) const = default;
};

template<std::size_t dim>
struct TileShape
{
    std::array<std::uint32_t, dim> shape; // the field's values per direction, ghosts included
    std::array<std::uint32_t, dim> pitch; // the values allocated per direction (>= shape)

    // the distance between neighbours along each direction (C order: the last contiguous)
    MKN_KUL_FN_SIG_RET constexpr std::array<std::size_t, dim> strides() const
    {
        std::array<std::size_t, dim> s{};
        s[dim - 1] = 1;
        for (std::size_t d = dim - 1; d > 0; --d)
            s[d - 1] = s[d] * pitch[d];
        return s;
    }
    MKN_KUL_FN_SIG_RET constexpr std::size_t values() const
    {
        std::size_t n = 1;
        for (auto const p : pitch)
            n *= p;
        return n;
    }
};

template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr TileShape<dim>
tile_shape(damn::core::Box<int, dim> const& tile,
           std::array<core::QtyCentering, dim> const& centering, std::uint32_t const ghost_width,
           TilePadding const& padding)
{
    auto const nodes = core::alloc_shape(tile, centering, ghost_width);
    TileShape<dim> s{};
    for (std::size_t d = 0; d < dim; ++d)
        s.shape[d] = s.pitch[d] = static_cast<std::uint32_t>(nodes[d]);
    if (padding.yee)
        for (std::size_t d = 1; d < dim; ++d)
            if (centering[d] == core::QtyCentering::dual)
                ++s.pitch[d];
    auto& row = s.pitch[dim - 1];
    row       = (row + padding.row_align - 1) / padding.row_align * padding.row_align;
    return s;
}

} // namespace plamn::models

#endif // PLAMN_MODELS_TILE_PADDING_HPP
