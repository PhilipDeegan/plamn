#ifndef PLAMN_INPUT_BOUNDARIES_HPP
#define PLAMN_INPUT_BOUNDARIES_HPP

#include "plamn/core/boundary/boundary_defs.hpp"

#include "plamn/input/def.hpp"

#include "damn/input/grid.hpp"

#include "mkn/kul/dao.hpp"

#include <array>
#include <cstddef>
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

// by core::BoundaryLocation: xlower, xupper, ylower, yupper, zlower, zupper
struct Boundaries
{
    std::array<std::optional<Boundary>, 6> faces{};

    auto& operator[](core::BoundaryLocation const l) { return faces[static_cast<std::size_t>(l)]; }
    auto const& operator[](core::BoundaryLocation const l) const
    {
        return faces[static_cast<std::size_t>(l)];
    }

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        auto& f       = self.faces;
        return std::tuple{dao::kv{"xlower", f[0]}, dao::kv{"xupper", f[1]},
                          dao::kv{"ylower", f[2]}, dao::kv{"yupper", f[3]},
                          dao::kv{"zlower", f[4]}, dao::kv{"zupper", f[5]}};
    }
};

// grid resolved (its periodic set per dimension): every non periodic direction's faces declare a
//  boundary (not none), none past the grid's dimension; an inflow state with, and only with, a
//  super magnetofast inflow
void check(Boundaries const& boundaries, damn::input::Grid const& grid);

inline void check(Boundaries const& boundaries, damn::input::Grid const& grid)
{
    static constexpr std::array<char const*, 6> names{"xlower", "xupper", "ylower",
                                                      "yupper", "zlower", "zupper"};
    std::size_t const dim = grid.periodic.size();
    for (std::size_t i = 0; i < names.size(); ++i)
    {
        std::string const where = std::string{"boundaries: "} + names[i];
        auto const& b           = boundaries.faces[i];
        std::size_t const d     = i / 2;
        if (d >= dim)
        {
            if (b)
                detail::fail(where + " past the grid's dimension");
            continue;
        }
        if (!grid.periodic[d] and (!b or b->type == Boundary::Type::None))
            detail::fail(where + ": direction " + std::string(1, "xyz"[d])
                         + " is not periodic but declares no boundary");
        if (b and (b->type == Boundary::Type::SuperMagnetofastInflow) != b->inflow.has_value())
            detail::fail(where
                         + ": an inflow state with, and only with, a super magnetofast "
                           "inflow");
    }
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_BOUNDARIES_HPP */
