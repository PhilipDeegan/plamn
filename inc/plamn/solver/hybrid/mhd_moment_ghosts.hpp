#ifndef PLAMN_SOLVER_HYBRID_MHD_MOMENT_GHOSTS_HPP
#define PLAMN_SOLVER_HYBRID_MHD_MOMENT_GHOSTS_HPP

// a hybrid level over an MHD level: its ion charge density and flux on its level ghost nodes from
//  MHD's primitives, where a hybrid level over a hybrid one refines the coarser level's (Ohm reads
//  the node beyond the level, which its level ghost particles' deposits do not complete):
//  doc/core/numerics/ohm_energy.md

#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/geometry/box.hpp"

#include <array>
#include <cstddef>
#include <vector>


namespace plamn::solver::hybrid
{
// patch's ion charge density and flux on its level ghost nodes (each of its cells around outside
//  the level: not in covered, inside domain where not periodic) from the primitives on those
//  cells, (1 - alpha) at the coarser step's start (over_mhd_old) + alpha at its end (over_mhd):
//  n q / m and n q V / m averaged over the node's cells, a cell under the density cut-off none
//  (as the level ghost particles are drawn and weighed in time)
template<typename Patch, typename Box>
void moments_from_mhd(Patch& patch, std::vector<Box> const& covered, Box const& domain,
                      std::array<bool, Box::dimension> const& periodic, double alpha);
} // namespace plamn::solver::hybrid


namespace plamn::solver::hybrid::detail
{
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
    auto const density = [&](auto const& prims, auto const& cell) {
        auto const n = (*prims[0])(cell) / m;
        return n >= cut_off ? n : 0.;
    };
    damn::core::for_each_amr_local(patch.layout, nodes, [&](auto const& amr, auto const& local) {
        if (own_node(amr))
            return;
        double n = 0;
        std::array<double, 3> F{};
        int count = 0;
        for (std::size_t corner = 0; corner < (std::size_t{1} << dim); ++corner)
        {
            auto cell_amr = amr;
            auto cell     = local;
            for (std::size_t d = 0; d < dim; ++d)
                if (!(corner >> d & 1))
                    --cell_amr[d], --cell[d];
            if (!detail::mhd_ghost_cell(cell_amr, covered, domain, periodic))
                return; // a cell of the level, or outside the domain: the deposit's
            auto const& now  = *patch.over_mhd;
            auto const& old  = *patch.over_mhd_old;
            auto const n_old = density(old, cell), n_new = density(now, cell);
            n += (1 - alpha) * n_old + alpha * n_new;
            for (std::size_t c = 0; c < 3; ++c)
                F[c] += (1 - alpha) * n_old * (*old[c + 1])(cell)
                        + alpha * n_new * (*now[c + 1])(cell);
            ++count;
        }
        (*patch.chargeDensity)(local) = q * n / count;
        for (std::size_t c = 0; c < 3; ++c)
            (*patch.chargeFlux[c])(local) = q * F[c] / count;
    });
}
} // namespace plamn::solver::hybrid


namespace plamn::solver::hybrid::detail
{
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
