#ifndef PLAMN_SIMULATOR_TILING_HPP
#define PLAMN_SIMULATOR_TILING_HPP

// the simulation's tiling from its dict: doc/simulator/tiling.md

#include "damn/core/data/tiles/tiling_options.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace plamn
{

namespace detail
{
    // a per axis value: as many as the simulation's dimensions, the rest the last given
    inline std::array<std::size_t, 3> per_axis(std::vector<int> const& values,
                                               std::string const& key)
    {
        if (values.empty() or values.size() > 3)
            throw std::runtime_error("plamn tiling: " + key + ": 1 to 3 values");
        std::array<std::size_t, 3> out{};
        for (std::size_t d = 0; d < 3; ++d)
        {
            auto const v = values[std::min(d, values.size() - 1)];
            if (v < 1)
                throw std::runtime_error("plamn tiling: " + key + ": values above 0");
            out[d] = static_cast<std::size_t>(v);
        }
        return out;
    }
} // namespace detail

// sim: the dict's "simulation". Its "tiling" (mode, then a tree per mode), every mode given read
//  and the mode active; none: damn's default_tiling()
template<typename Dict>
damn::core::TilingSpec tiling_from(Dict const& sim)
{
    using namespace damn::core;
    using enum TilingMode;
    if (!sim.contains("tiling"))
        return default_tiling();

    auto const& tiling = sim["tiling"];
    TilingSpec spec;
    if (tiling.contains("greedy"))
    {
        auto const& g          = tiling["greedy"];
        int const min          = g["min_tile_size"];
        int const max          = g["max_tile_size"];
        int const split        = g["min_patch_size_before_split"];
        std::string const axes = g["greedy_axis"];
        spec.set<greedy>({.min_tile_size               = static_cast<std::size_t>(min),
                          .max_tile_size               = static_cast<std::size_t>(max),
                          .min_patch_size_before_split = static_cast<std::size_t>(split),
                          .greedy_axis                 = TilingOptions::axes_of(axes)});
    }
    if (tiling.contains("fit"))
    {
        std::vector<int> const max = tiling["fit"]["max_tile_size"];
        spec.set<fit>({detail::per_axis(max, "fit/max_tile_size")});
    }
    if (tiling.contains("count"))
    {
        std::vector<int> const counts = tiling["count"]["counts"];
        spec.set<count>({detail::per_axis(counts, "count/counts")});
    }
    std::string const mode = tiling["mode"];
    spec.select(mode);
    spec([](auto const& dao) { dao.validate(); }); // throws if the mode's tree is missing
    return spec;
}

} // namespace plamn

#endif /*PLAMN_SIMULATOR_TILING_HPP*/
