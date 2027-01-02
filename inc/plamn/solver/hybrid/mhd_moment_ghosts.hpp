#ifndef PLAMN_SOLVER_HYBRID_MHD_MOMENT_GHOSTS_HPP
#define PLAMN_SOLVER_HYBRID_MHD_MOMENT_GHOSTS_HPP

// a hybrid level over an MHD level: its ion charge density and flux on its level ghost nodes from
//  MHD's primitives, where a hybrid level over a hybrid one refines the coarser level's (Ohm reads
//  the node beyond the level, which its level ghost particles' deposits do not complete):
//  doc/core/numerics/ohm_energy.md

#include "plamn/models/hybrid/sets.hpp"

#include "damn/amr/field_resource.hpp"
#include "damn/amr/leases.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>


namespace plamn::solver::hybrid
{
// the fields moments_from_mhd writes (fill) and reads (read): tiled patches lease them
inline constexpr std::array<char const*, 4> mhd_ghost_moment_names{
    "ions_charge_density", "ions_charge_flux_x", "ions_charge_flux_y", "ions_charge_flux_z"};

// patch's ion charge density and flux on its level ghost nodes (each of its cells around outside
//  the level: not in covered, inside domain where not periodic) from the primitives on those
//  cells, (1 - alpha) at the coarser step's start (over_mhd_old) + alpha at its end (over_mhd):
//  n q / m and n q V / m averaged over the node's cells, a cell under the density cut-off none
//  (as the level ghost particles are drawn and weighed in time). Tiled patches: on their leased
//  untiled temporaries (mhd_ghost_moment_names filled, models::hybrid's primitives read)
template<typename Patch, typename Box>
void moments_from_mhd(Patch& patch, std::vector<Box> const& covered, Box const& domain,
                      std::array<bool, Box::dimension> const& periodic, double alpha);
} // namespace plamn::solver::hybrid


namespace plamn::solver::hybrid::detail
{
// patch's field resource name (a leased temporary if tiled)
template<typename Patch>
auto mhd_ghost_field(Patch& patch, std::string_view name);

// cell is a level ghost cell with primitives: outside covered, inside domain where not periodic
template<typename Box>
bool mhd_ghost_cell(auto const& cell, std::vector<Box> const& covered, Box const& domain,
                    std::array<bool, Box::dimension> const& periodic);
} // namespace plamn::solver::hybrid::detail


namespace plamn::solver::hybrid
{
template<typename Patch, typename Box>
void moments_from_mhd(Patch& patch, std::vector<Box> const& covered, Box const& domain,
                      std::array<bool, Box::dimension> const& periodic, double const alpha)
{
    auto constexpr dim = Box::dimension;
    auto constexpr gw  = static_cast<int>(Patch::field_ghost_width);
    auto const& pop    = *patch.ions.begin(); // one population over MHD (coupling::spawn)
    auto const q = pop.charge(), m = pop.mass();
    auto const cut_off = pop.input().density_cut_off;
    auto const& cells  = patch.layout.cells;

    std::array<decltype(detail::mhd_ghost_field(patch, "")), 4> moments, now, old;
    for (std::size_t i = 0; i < 4; ++i)
    {
        moments[i] = detail::mhd_ghost_field(patch, mhd_ghost_moment_names[i]);
        now[i]     = detail::mhd_ghost_field(patch, models::hybrid::mhd_prim_names[i]);
        old[i]     = detail::mhd_ghost_field(patch, models::hybrid::mhd_prim_old_names[i]);
    }
    auto const at
        = [&](auto const& r, auto const& amr) -> auto& { return damn::amr::value(r, cells, amr); };
    // the coarser step's start and end, weighed in time
    std::array const ends{std::pair{&old, 1 - alpha}, std::pair{&now, alpha}};
    auto const density = [&](auto const& prims, auto const& cell) {
        auto const n = at(prims[0], cell) / m;
        return n >= cut_off ? n : 0.;
    };

    // nodes whose cells around (node - 1, node per direction) are all in the ghost box
    Box nodes = cells;
    for (std::size_t d = 0; d < dim; ++d)
    {
        nodes.lower[d] = cells.lower[d] - gw + 1;
        nodes.upper[d] = cells.upper[d] + gw;
    }
    auto const own_node = [&](auto const& amr) { // the patch's domain nodes
        for (std::size_t d = 0; d < dim; ++d)
            if (amr[d] < cells.lower[d] or amr[d] > cells.upper[d] + 1)
                return false;
        return true;
    };
    damn::core::for_each_point(nodes, [&](auto const& amr) {
        if (own_node(amr))
            return;
        double n = 0;
        std::array<double, 3> F{};
        int count = 0;
        for (std::size_t corner = 0; corner < (std::size_t{1} << dim); ++corner)
        {
            auto cell = amr;
            for (std::size_t d = 0; d < dim; ++d)
                if (!(corner >> d & 1))
                    --cell[d];
            if (!detail::mhd_ghost_cell(cell, covered, domain, periodic))
                return; // a cell of the level, or outside the domain: the deposit's
            for (auto const& [prims, weight] : ends)
                if (weight > 0) // an end not weighed may not be written yet
                {
                    auto const n_end = density(*prims, cell);
                    n += weight * n_end;
                    for (std::size_t c = 0; c < 3; ++c)
                        F[c] += weight * n_end * at((*prims)[c + 1], cell);
                }
            ++count;
        }
        at(moments[0], amr) = q * n / count;
        for (std::size_t c = 0; c < 3; ++c)
            at(moments[c + 1], amr) = q * F[c] / count;
    });
}
} // namespace plamn::solver::hybrid


namespace plamn::solver::hybrid::detail
{
template<typename Patch>
auto mhd_ghost_field(Patch& patch, std::string_view const name)
{
    using Resource = damn::amr::FieldResource<damn::amr::resource_field_t<Patch>,
                                              static_cast<std::uint32_t>(Patch::field_ghost_width)>;
    Resource out{nullptr};
    damn::amr::with_resource(patch, name, [&](auto& r) {
        if constexpr (std::is_same_v<std::decay_t<decltype(r)>, Resource>)
            out = r;
    });
    if (!out.field)
        throw std::logic_error("plamn moments_from_mhd: no field " + std::string{name}
                               + (damn::amr::TiledFieldsPatch<Patch> ? " leased" : ""));
    return out;
}

template<typename Box>
bool mhd_ghost_cell(auto const& cell, std::vector<Box> const& covered, Box const& domain,
                    std::array<bool, Box::dimension> const& periodic)
{
    for (std::size_t d = 0; d < Box::dimension; ++d)
        if (!periodic[d] and (cell[d] < domain.lower[d] or cell[d] > domain.upper[d]))
            return false;
    for (auto const& box : covered)
        if (damn::core::isIn(cell, box))
            return false;
    return true;
}
} // namespace plamn::solver::hybrid::detail

#endif // PLAMN_SOLVER_HYBRID_MHD_MOMENT_GHOSTS_HPP
