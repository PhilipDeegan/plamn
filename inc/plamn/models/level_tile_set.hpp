#ifndef PLAMN_MODELS_LEVEL_TILE_SET_HPP
#define PLAMN_MODELS_LEVEL_TILE_SET_HPP

// a level's local patches as their tiles: the boxes of patch p its chunk, tiles 0..N-1 (untiled:
//  the patch box alone), and per centering each tile's place in the patch's slice of a field:
//  doc/models/level_sets.md

#include "plamn/core/data/grid/layout.hpp"
#include "plamn/core/models/quantities/quantity.hpp"

#include "damn/core/data/tiles/tile_set_mapper.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/memory/allocators.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/math.hpp"
#include "mkn/kul/span.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <utility>
#include <vector>

namespace plamn::models
{
template<std::size_t dim, bool tiled>
class LevelTileSet
{
public:
    using Box_t     = damn::core::Box<int, dim>;
    using Centering = std::array<core::QtyCentering, dim>;

    // a tile's first value aligned to this many values (LevelArena's, vectorised loops')
    static constexpr std::size_t align = damn::aligned_bytes / sizeof(double);
    // every centering: primal or dual per direction
    static constexpr std::size_t n_centerings = std::size_t{1} << dim;

    // the level's local patches' cell boxes, in its order; the fields' ghost width
    LevelTileSet(std::vector<Box_t> const& patches, std::uint32_t const ghost_width)
    {
        std::vector<Box_t> boxes;
        std::vector<std::size_t> n_tiles;
        for (auto const& patch : patches)
        {
            auto const before = boxes.size();
            if constexpr (tiled)
            {
                BoxTiles tiles{patch};
                damn::core::tile_set_make_tiles(tiles, damn::core::TilingOptions::from_env());
                boxes.insert(boxes.end(), tiles.tiles_.begin(), tiles.tiles_.end());
            }
            else
                boxes.push_back(patch);
            n_tiles.push_back(boxes.size() - before);
        }

        for (std::size_t c = 0; c < n_centerings; ++c)
        {
            auto const centering = centering_of(c);
            std::vector<std::size_t> offsets;
            offsets.reserve(boxes.size());
            std::size_t t = 0;
            for (std::size_t p = 0; p < n_tiles.size(); ++p)
            {
                std::size_t at = 0;
                for (std::size_t i = 0; i < n_tiles[p]; ++i, ++t)
                {
                    offsets.push_back(at);
                    at += aligned_(mkn::kul::math::product(
                        core::alloc_shape(boxes[t], centering, ghost_width), std::size_t{1}));
                }
                slices_[c].push_back(at);
            }
            offsets_[c] = mkn::kul::owned_span_set<std::size_t>(std::move(offsets), n_tiles);
        }
        boxes_ = mkn::kul::owned_span_set<Box_t>(std::move(boxes), n_tiles);
    }

    MKN_KUL_FN_SIG_RET std::size_t patches() const { return boxes_->spans(); }

    // patch p's tiles' boxes, 0..N-1
    MKN_KUL_FN_SIG_RET auto tiles(std::size_t const p) const { return (*boxes_)[p]; }

    // patch p's tiles' offsets in its slice of a field of centering c, and the slice's values
    MKN_KUL_FN_SIG_RET auto offsets(Centering const& c, std::size_t const p) const
    {
        return (*offsets_[index_of(c)])[p];
    }
    MKN_KUL_FN_SIG_RET std::size_t slice(Centering const& c, std::size_t const p) const
    {
        return slices_[index_of(c)][p];
    }

    // bit d of a centering's index set: dual in direction d
    MKN_KUL_FN_SIG_RET static constexpr std::size_t index_of(Centering const& c)
    {
        std::size_t i = 0;
        for (std::size_t d = 0; d < dim; ++d)
            if (c[d] == core::QtyCentering::dual)
                i |= std::size_t{1} << d;
        return i;
    }
    MKN_KUL_FN_SIG_RET static constexpr Centering centering_of(std::size_t const i)
    {
        Centering c{};
        for (std::size_t d = 0; d < dim; ++d)
            c[d] = (i >> d) & 1 ? core::QtyCentering::dual : core::QtyCentering::primal;
        return c;
    }

private:
    // damn's tiler on boxes alone: a patch's tiles as a tile set's (same options, same order),
    //  without its cells' map
    struct BoxTiles
    {
        using Box_t                     = damn::core::Box<int, dim>;
        using value_type                = Box_t;
        static constexpr auto dimension = dim;

        Box_t box_;
        std::vector<Box_t> tiles_{};

        Box_t const& box() const { return box_; }
        std::vector<Box_t>& operator()() { return tiles_; }
    };

    static std::size_t aligned_(std::size_t const n) { return (n + align - 1) / align * align; }

    std::shared_ptr<mkn::kul::SpanSet<Box_t>> boxes_;
    std::array<std::shared_ptr<mkn::kul::SpanSet<std::size_t>>, n_centerings> offsets_;
    std::array<std::vector<std::size_t>, n_centerings> slices_;
};

} // namespace plamn::models

#endif // PLAMN_MODELS_LEVEL_TILE_SET_HPP
