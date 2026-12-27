#ifndef PLAMN_CORE_DATA_FIELD_INITIALIZERS_FIELD_USER_INITIALIZER_HPP
#define PLAMN_CORE_DATA_FIELD_INITIALIZERS_FIELD_USER_INITIALIZER_HPP

#include "plamn/core/data/field/field_tiles.hpp"
#include "plamn/core/data/grid/coordinates.hpp"
#include "plamn/core/models/quantities/quantity.hpp"

#include "damn/core/geometry/centered_box.hpp"
#include "damn/core/memory/span.hpp"

#include "mkn/kul/span.hpp"

#include <cstddef>
#include <memory>

namespace plamn::core
{

class FieldUserFunctionInitializer
{
    void static _initialize(auto& field, auto const& layout, auto const& init)
    {
        auto const coords = coordinate_vectors(layout.dx, centered_ghost_box(layout, field),
                                               centering(layout, field));

        std::shared_ptr<mkn::kul::Span<double, damn::core::default_span_size_t>>
            gridPtr // keep grid data alive
            = init(coords.spans());

        mkn::kul::Span<double, damn::core::default_span_size_t>& grid = *gridPtr;

        for (std::size_t i = 0; i < coords.size(); ++i)
            field(to_local(layout, coords.points[i])) = grid[i];
    }

public:
    template<typename Field>
    void static initialize(Field& field, auto const& layout, auto const& init)
    {
        auto constexpr static is_field_tile_set = is_field_tile_set_v<Field>;

        if constexpr (is_field_tile_set)
            for (auto& tile : field())
                _initialize(tile(), tile.layout(), init);
        else
            _initialize(field, layout, init);
    }
};


} // namespace plamn::core

#endif
