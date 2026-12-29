#ifndef PLAMN_INPUT_BOUNDARIES_HPP
#define PLAMN_INPUT_BOUNDARIES_HPP

#include "plamn/core/boundary/boundary_defs.hpp"
#include "plamn/core/data/grid/layout_defs.hpp"

#include "plamn/input/def.hpp"

#include "damn/input/grid.hpp"

#include "mkn/kul/dao.hpp"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao


// pyphare's names (its boundary types, "-" for "_")
template<>
struct mkn::kul::dao::names<plamn::core::BoundaryType>
{
    static constexpr std::string_view of[]
        = {"none", "reflective", "super-magnetofast-inflow", "open"};
};


// the domain's physical boundaries, per face (doc/input.md): a non periodic direction's two
//  faces each declare one
namespace plamn::input
{

// a super magnetofast inflow's state, constant
struct Inflow
{
    double density  = 0;
    double pressure = 0;
    std::array<double, 3> velocity{};
    std::array<double, 3> B{};

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"density", self.density}, dao::kv{"pressure", self.pressure},
                          dao::kv{"velocity", self.velocity}, dao::kv{"B", self.B}};
    }
};

// inflow: SuperMagnetofastInflow's, and only its
struct Boundary
{
    using Type = core::BoundaryType;

    Type type = Type::None;
    std::optional<Inflow> inflow{};

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"type", self.type, dao::required},
                          dao::kv{"inflow", self.inflow}};
    }
};

// a direction's two faces
struct Faces
{
    std::optional<Boundary> lower{}, upper{};

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"lower", self.lower}, dao::kv{"upper", self.upper}};
    }
};

// boundaries.x.upper: a face per direction and side (pyphare's xupper)
struct Boundaries
{
    Faces x{}, y{}, z{};

    // direction d's faces: x, y, z
    template<typename Self>
    static auto& of(Self& self, std::size_t const d)
    {
        return d == 0 ? self.x : d == 1 ? self.y : self.z;
    }
    auto& direction(std::size_t const d) { return of(*this, d); }
    auto const& direction(std::size_t const d) const { return of(*this, d); }

    // the face at a location
    template<typename Self>
    static auto& at(Self& self, core::BoundaryLocation const l)
    {
        auto& faces = of(self, static_cast<std::size_t>(core::direction_of(l)));
        return core::side_of(l) == core::Side::Lower ? faces.lower : faces.upper;
    }
    auto& operator[](core::BoundaryLocation const l) { return at(*this, l); }
    auto const& operator[](core::BoundaryLocation const l) const { return at(*this, l); }

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"x", self.x}, dao::kv{"y", self.y}, dao::kv{"z", self.z}};
    }
};

// grid resolved (its periodic set per dimension): every non periodic direction's faces declare a
//  boundary (not none), none past the grid's dimension; an inflow state with, and only with, a
//  super magnetofast inflow
void check(Boundaries const& boundaries, damn::input::Grid const& grid);

inline void check(Boundaries const& boundaries, damn::input::Grid const& grid)
{
    std::size_t const dim = grid.periodic.size();
    for (std::size_t d = 0; d < 3; ++d)
    {
        auto const& faces = boundaries.direction(d);
        for (auto const& [side, b] : {std::pair{"lower", &faces.lower}, {"upper", &faces.upper}})
        {
            std::string const where
                = std::string{"boundaries: "} + std::string(1, "xyz"[d]) + "." + side;
            if (d >= dim)
            {
                if (*b)
                    detail::fail(where + " past the grid's dimension");
                continue;
            }
            if (!grid.periodic[d] and (!*b or (*b)->type == Boundary::Type::None))
                detail::fail(where + ": direction " + std::string(1, "xyz"[d])
                             + " is not periodic but declares no boundary");
            if (*b
                and ((*b)->type == Boundary::Type::SuperMagnetofastInflow)
                        != (*b)->inflow.has_value())
                detail::fail(where
                             + ": an inflow state with, and only with, a super magnetofast "
                               "inflow");
        }
    }
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_BOUNDARIES_HPP */
