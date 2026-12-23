#ifndef PLAMN_INPUT_DICT_BOUNDARIES_HPP
#define PLAMN_INPUT_DICT_BOUNDARIES_HPP

#include "plamn/core/boundary/boundary_defs.hpp"

#include "plamn/input/boundaries.hpp"
#include "plamn/input/def.hpp"
#include "plamn/input/dict/reader.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string>

// the domain's physical boundaries from simulation/grid/domain_boundaries (input/dict/reader.hpp)
namespace plamn::input::dict
{

// <location>/type: core::BoundaryType's value (pyphare's add_enum_int); an inflow's density,
//  pressure, velocity/{x,y,z} and B/{x,y,z} beside it
inline Boundaries boundaries(Reader& r)
{
    static constexpr std::array<char const*, 6> names{"xlower", "xupper", "ylower",
                                                      "yupper", "zlower", "zupper"};
    std::string const b = simulation + "grid/domain_boundaries/";
    Boundaries out;
    for (std::size_t i = 0; i < names.size(); ++i)
    {
        std::string const at = b + names[i] + "/";
        auto const type      = r.maybe<int>(at + "type");
        if (!type)
            continue;
        if (*type < 0 or *type > static_cast<int>(core::BoundaryType::Open))
            input::detail::fail(at + "type " + std::to_string(*type) + " out of range");
        auto& boundary = out[static_cast<core::BoundaryLocation>(i)].emplace(
            Boundary{.type = static_cast<core::BoundaryType>(*type)});
        if (boundary.type != core::BoundaryType::SuperMagnetofastInflow)
            continue;
        auto const xyz = [&](std::string const& key) {
            std::array<double, 3> v{};
            for (std::size_t c = 0; c < 3; ++c)
                v[c] = r.need<double>(at + key + "/" + std::string(1, "xyz"[c]));
            return v;
        };
        boundary.inflow = Inflow{.density  = r.need<double>(at + "density"),
                                 .pressure = r.need<double>(at + "pressure"),
                                 .velocity = xyz("velocity"),
                                 .B        = xyz("B")};
    }
    return out;
}

} // namespace plamn::input::dict

#endif /* PLAMN_INPUT_DICT_BOUNDARIES_HPP */
