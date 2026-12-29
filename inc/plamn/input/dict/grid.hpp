#ifndef PLAMN_INPUT_DICT_GRID_HPP
#define PLAMN_INPUT_DICT_GRID_HPP

#include "plamn/input/dict/reader.hpp"

#include "damn/input/grid.hpp"

#include <cstddef>
#include <string>

// the grid from simulation/grid (input/dict/reader.hpp)
namespace plamn::input::dict
{

inline damn::input::Grid grid(Reader& r, std::size_t const dim)
{
    std::string const g = simulation + "grid/";
    r.maybe<std::string>(g + "layout_type"); // yee, the only one
    return {.cells    = r.per_dimension<int>(g + "nbr_cells", dim),
            .dl       = r.per_dimension<double>(g + "meshsize", dim),
            .origin   = r.per_dimension<double>(g + "origin", dim),
            .periodic = r.per_dimension<bool>(g + "periodicities", dim)};
}

} // namespace plamn::input::dict

#endif /* PLAMN_INPUT_DICT_GRID_HPP */
