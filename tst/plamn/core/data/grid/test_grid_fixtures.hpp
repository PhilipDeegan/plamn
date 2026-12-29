#ifndef PLAMN_TEST_CORE_DATA_TEST_GRID_FIXTURES_HPP
#define PLAMN_TEST_CORE_DATA_TEST_GRID_FIXTURES_HPP

#include "plamn/core/def.hpp"

#include "tst/plamn/core/data/field/test_field_fixtures.hpp"
#include "tst/plamn/core/data/field/test_field_reduce.hpp"

#include "damn/core/data/grid/grid.hpp"
#include "damn/core/data/grid/grid_tiles.hpp"

#include "mkn/kul/equality.hpp"

namespace plamn::core
{


template<typename... T0s, typename... T1s>
mkn::kul::EqualityReport compare_reduced_fields(damn::core::GridTileSet<T0s...> const& ref,
                                                damn::core::Grid<T1s...> const& cmp,
                                                double const diff = 1e-15)
{
    if (!ref.size() != cmp.size())
        return mkn::kul::EqualityReport{false, "Grid/GridTileset shape/size mismatch"};
    auto tmp = cmp;
    tmp.zero();
    reduce_into(tmp, ref);
    return compare_fields(*tmp, *cmp, diff);
}


template<typename... T0s, typename... T1s>
mkn::kul::EqualityReport compare_reduced_fields(damn::core::Grid<T0s...> const& ref,
                                                damn::core::GridTileSet<T1s...> const& cmp,
                                                double const diff = 1e-15)
{
    if (ref.size() != cmp.size())
        return mkn::kul::EqualityReport{false, "Grid/GridTileset shape/size mismatch"};
    auto tmp = ref;
    tmp.zero();
    reduce_into(tmp, cmp);
    return compare_fields(*ref, *tmp, diff);
}


template<typename... T0s, typename... T1s>
mkn::kul::EqualityReport compare_fields(damn::core::GridTileSet<T0s...> const& ref,
                                        damn::core::Grid<T1s...> const& cmp,
                                        double const diff = 1e-15)
{
    if (ref.size() != cmp.size())
        return mkn::kul::EqualityReport{false, "Grid/GridTileset shape/size mismatch"};
    auto tmp = cmp;
    tmp.zero();
    reduce_single(tmp, ref);
    return compare_fields(*tmp, *cmp, diff);
}


template<typename... T0s, typename... T1s>
mkn::kul::EqualityReport compare_fields(damn::core::Grid<T0s...> const& ref,
                                        damn::core::GridTileSet<T1s...> const& cmp,
                                        double const diff = 1e-15)
{
    if (ref.size() != cmp.size())
        return mkn::kul::EqualityReport{false, "Grid/GridTileset shape/size mismatch"};
    auto tmp = ref;
    tmp.zero();
    reduce_single(tmp, cmp);
    return compare_fields(*ref, *tmp, diff);
}


template<typename... T0s, typename... T1s>
mkn::kul::EqualityReport compare_reduced_fields(damn::core::Grid<T0s...> const& ref,
                                                damn::core::Grid<T1s...> const& cmp,
                                                double const diff = 1e-15)
{
    if (ref.size() != cmp.size())
        return mkn::kul::EqualityReport{false, "Grid shape/size mismatch"};
    return compare_fields(*ref, *cmp, diff);
}


template<auto opts>
void zero_ghost_layer(damn::core::basic::Field<opts>& f, auto const& layout)
{
    for (auto const& ghost : ghost_box(layout, f).remove(domain_box(layout, f)))
        damn::core::for_each_point(ghost, [&](auto const& bix) { f(bix) = 0; });
}

template<typename Layout_t, typename Grid_t, typename Field_t>
void zero_ghost_layer(damn::core::FieldTileSet<Layout_t, Grid_t, Field_t>& ts,
                      Layout_t const& layout)
{
    auto const pq = ts.physicalQuantity();
    for (auto const& ghost : ghost_box(layout, pq).remove(domain_box(layout, pq)))
        for (auto& tile : ts())
        {
            auto const tile_gb = centered_ghost_box(tile.layout(), pq);
            if (auto const overlap = to_amr(layout, ghost) * tile_gb)
                damn::core::for_each_point(*overlap, [&](auto const& bix) {
                    tile()((bix - tile_gb.lower).as_unsigned()) = 0;
                });
        }
}

} // namespace plamn::core


#endif /*PLAMN_TEST_CORE_DATA_TEST_GRID_FIXTURES_HPP*/
