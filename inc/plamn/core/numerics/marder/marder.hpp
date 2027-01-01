#ifndef PLAMN_CORE_NUMERICS_MARDER_MARDER_HPP
#define PLAMN_CORE_NUMERICS_MARDER_MARDER_HPP

#include "plamn/core/numerics/differential_operators.hpp"

#include "damn/core/geometry/centering.hpp"
#include "damn/core/memory/scratch.hpp"

#include <array>
#include <cassert>
#include <cstddef>

// one step of Marder (Langdon) divergence cleaning of E: doc/core/numerics/marder.md

namespace plamn::core
{
// F = div E - c2 rho on rho's (primal) domain nodes, then E += d dt grad F on each E component's
//  domain nodes; c2 = (c/V_A)^2. F reads one ghost layer of E, rho its domain; E's ghosts are
//  filled again after. The correction is a discrete gradient: its discrete curl is zero
struct Marder
{
    double c2 = 0, d = 0;

    template<typename Layout>
    void operator()(Layout const& layout, auto& E, auto const& rho, double dt) const;
};

// d for the dimensionless strength s = d dt sum_i 2/dx_i^2 (s = 1/2 removes the grid scale mode in
//  one step, s <= 1 is stable)
template<typename Layout>
double marder_coefficient(Layout const& layout, double s, double dt);
} // namespace plamn::core


namespace plamn::core::detail
{
using MarderNodes_t = std::array<std::size_t, 3>;

// a field's domain nodes and strides, indices padded to three directions at the front, the last
//  contiguous
struct MarderNodes
{
    MarderNodes_t lo{0, 0, 0}, hi{0, 0, 0}, strides{0, 0, 1};
};

template<typename Layout>
MarderNodes marder_nodes(Layout const& layout, auto const& field)
{
    auto constexpr dim = Layout::dimension;
    auto constexpr pad = 3 - dim;
    auto const domain  = local_domain_box(layout.cells, centering_of<dim>(field),
                                          Layout::options.field_ghost_width);
    MarderNodes_t shape{1, 1, 1};
    MarderNodes nodes;
    for (std::size_t d = 0; d < dim; ++d)
    {
        shape[pad + d]    = field.shape()[d];
        nodes.lo[pad + d] = domain.lower[d];
        nodes.hi[pad + d] = domain.upper[d];
        assert(nodes.lo[pad + d] >= 1 and nodes.hi[pad + d] + 1 < shape[pad + d]);
    }
    nodes.strides = {shape[1] * shape[2], shape[2], 1};
    return nodes;
}

// fn(n, m): n the index in the first field of its nodes lo ... hi, m the index of the node of the
//  same local indices in the second field
void for_each_marder_node(MarderNodes const& first, MarderNodes const& second, auto&& fn)
{
    auto const& [lo, hi, s] = first;
    auto const& t           = second.strides;
    for (auto i = lo[0]; i <= hi[0]; ++i)
        for (auto j = lo[1]; j <= hi[1]; ++j)
        {
            auto const row  = i * s[0] + j * s[1];
            auto const row2 = i * t[0] + j * t[1];
            for (auto k = lo[2]; k <= hi[2]; ++k)
                fn(row + k, row2 + k);
        }
}
} // namespace plamn::core::detail


namespace plamn::core
{
template<typename Layout>
void Marder::operator()(Layout const& layout, auto& E, auto const& rho, double const dt) const
{
    auto constexpr dim = Layout::dimension;
    auto constexpr pad = 3 - dim;
    assert([&] {
        for (auto const c : centering_of<dim>(rho))
            if (c != damn::core::Centering::primal)
                return false;
        return true;
    }());
    auto const rho_nodes = detail::marder_nodes(layout, rho);

    damn::core::Scratch<double> scratch{rho.size()};
    auto* const F = scratch.data();

    // F = -c2 rho, then + dE_d/dx_d: dual node i is at i + 1/2
    detail::for_each_marder_node(rho_nodes, rho_nodes,
                                 [&](auto const n, auto) { F[n] = -c2 * rho.data()[n]; });
    for (std::size_t d = 0; d < dim; ++d)
    {
        auto const& Ed     = E[d];
        auto const E_nodes = detail::marder_nodes(layout, Ed);
        auto const stride  = E_nodes.strides[pad + d];
        auto const inverse = 1. / layout.dx[d];
        detail::for_each_marder_node(rho_nodes, E_nodes, [&](auto const n, auto const m) {
            F[n] += (Ed.data()[m] - Ed.data()[m - stride]) * inverse;
        });
    }

    // E_d += d dt dF/dx_d, from primal nodes i and i + 1 around dual node i; the components along
    //  directions the grid does not have unchanged
    for (std::size_t c = 0; c < dim; ++c)
    {
        auto& Ec          = E[c];
        auto const stride = rho_nodes.strides[pad + c];
        auto const factor = d * dt / layout.dx[c];
        detail::for_each_marder_node(
            detail::marder_nodes(layout, Ec), rho_nodes,
            [&](auto const m, auto const n) { Ec.data()[m] += factor * (F[n + stride] - F[n]); });
    }
}

template<typename Layout>
double marder_coefficient(Layout const& layout, double const s, double const dt)
{
    double sum = 0.;
    for (auto const dx : layout.dx)
        sum += 2. / (dx * dx);
    return s / (dt * sum);
}
} // namespace plamn::core

#endif /* PLAMN_CORE_NUMERICS_MARDER_MARDER_HPP */
