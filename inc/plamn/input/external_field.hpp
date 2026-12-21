#ifndef PLAMN_INPUT_EXTERNAL_FIELD_HPP
#define PLAMN_INPUT_EXTERNAL_FIELD_HPP

#include "plamn/initializer/data_provider.hpp"

#include "plamn/core/models/external_field_def.hpp"

#include "damn/core/one_of.hpp"

#include "mkn/kul/dao.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

// an external magnetic field as input (doc/core/models/external_field.md): B0 = curl A0, A0 a
//  dipole's or the user's functions of space and time
template<>
struct mkn::kul::dao::names<plamn::core::ExternalFieldType>
{
    static constexpr std::string_view of[] = {"dipole", "user-defined"};
};


namespace plamn::input
{

// what gives a quantity in time: a function of the coordinates, x[, y[, z]], and t
struct TimeProfile
{
    initializer::SpaceTimeFunction function{};
    bool python = false; // a python callable: called holding the GIL

    explicit operator bool() const { return static_cast<bool>(function); }
};

// a dipole at position of moment (one per dimension, 2D or 3D), its field uniform within radius
//  (0: a point dipole, given: there is no default)
struct Dipole
{
    std::vector<double> position{}, moment{};
    std::optional<double> radius{};

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"position", self.position, dao::required},
                          dao::kv{"moment", self.moment, dao::required},
                          dao::kv{"radius", self.radius, dao::required}};
    }
};

// A0 the user's functions, x, y and z components; with its time derivative's if it depends on
//  time
struct Potential
{
    std::array<TimeProfile, 3> potential{};
    std::optional<std::array<TimeProfile, 3>> time_derivative{};

    static auto fields(auto&) { return std::tuple{}; }
};

using ExternalField = damn::core::OneOf<core::ExternalFieldType, Dipole, Potential>;

// ef checked for a simulation of dim dimensions
void check(ExternalField const& ef, std::size_t dim);

} // namespace plamn::input


namespace plamn::input
{

inline void check(ExternalField const& ef, std::size_t const dim)
{
    auto const fail = [](std::string const& what) {
        throw std::runtime_error("plamn::input: external_field: " + what);
    };
    ef([&](auto const& field) {
        using Field_t = std::remove_cvref_t<decltype(field)>;
        if constexpr (std::is_same_v<Field_t, Dipole>)
        {
            if (dim == 1)
                fail("a dipole in 1D makes no sense");
            if (field.position.size() != dim or field.moment.size() != dim)
                fail("a dipole's position and moment: one per dimension");
            if (!field.radius or !std::isfinite(*field.radius) or *field.radius < 0)
                fail("a dipole's radius: given, finite, >= 0");
        }
        else
        {
            for (auto const& a : field.potential)
                if (!a)
                    fail("the potential's three components");
            if (field.time_derivative)
                for (auto const& a : *field.time_derivative)
                    if (!a)
                        fail("the potential's time derivative's three components");
        }
    });
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_EXTERNAL_FIELD_HPP */
