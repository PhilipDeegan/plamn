#ifndef PLAMN_INPUT_DICT_EXTERNAL_FIELD_HPP
#define PLAMN_INPUT_DICT_EXTERNAL_FIELD_HPP

#include "plamn/core/models/external_field_def.hpp"

#include "plamn/input/dict/reader.hpp"
#include "plamn/input/external_field.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

// the external field from simulation/external_field (input/dict/reader.hpp)
namespace plamn::input::dict
{

// none if the dict has none; one there needs its type
inline std::optional<ExternalField> external_field(Reader& r, std::size_t const dim)
{
    using core::ExternalFieldType;
    std::string const e = simulation + "external_field/";
    auto const type     = r.maybe<int>(e + "type");
    if (!type)
    {
        if (r.find(simulation + "external_field"))
            throw std::runtime_error("plamn::input: external_field: its type, required");
        return std::nullopt;
    }
    switch (static_cast<ExternalFieldType>(*type))
    {
        case ExternalFieldType::Dipole:
            return ExternalField::of<ExternalFieldType::Dipole>(
                {.position = r.per_dimension<double>(e + "position", dim),
                 .moment   = r.per_dimension<double>(e + "moment", dim),
                 .radius   = r.maybe<double>(e + "radius")});
        case ExternalFieldType::UserDefined: {
            auto const components = [&](std::string const& path) {
                std::array<TimeProfile, 3> a;
                for (std::size_t c = 0; c < 3; ++c)
                    a[c] = r.time_profile(path + "/" + std::string(1, "xyz"[c]));
                return a;
            };
            Potential p{.potential = components(e + "potential")};
            if (r.maybe<bool>(e + "is_time_dependent").value_or(false))
                p.time_derivative = components(e + "potential_time_derivative");
            return ExternalField::of<ExternalFieldType::UserDefined>(std::move(p));
        }
    }
    throw std::runtime_error("plamn::input: external_field: unknown type " + std::to_string(*type));
}

} // namespace plamn::input::dict

#endif /* PLAMN_INPUT_DICT_EXTERNAL_FIELD_HPP */
