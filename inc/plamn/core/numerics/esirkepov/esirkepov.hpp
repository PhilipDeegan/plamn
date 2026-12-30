#ifndef PLAMN_CORE_NUMERICS_ESIRKEPOV_ESIRKEPOV_HPP
#define PLAMN_CORE_NUMERICS_ESIRKEPOV_ESIRKEPOV_HPP

#include "plamn/core/data/particles/particle_iteration.hpp"
#include "plamn/core/numerics/mesh/stencil.hpp"

#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/point.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

// a charge conserving current deposit (Esirkepov 2001, Comput. Phys. Commun. 135, 144), the fully
//  kinetic model's J: doc/core/numerics/esirkepov.md

namespace plamn::core
{
// a particle's current is that of its straight motion from x - back (dt/2) v to x + front (dt/2) v
//  over (back + front) dt/2: back = front = 1, particles at n, is the leapfrog's J at n. charge
//  deposits q w at x + time_shift v with the same shapes: the two ends then satisfy the discrete
//  continuity equation to round off. J is Yee centred: along a direction of the grid dual in it
//  and primal in the others, along a direction the grid does not resolve primal
template<std::size_t dim, std::size_t order>
struct Esirkepov
{
    static_assert(dim >= 1 and dim <= 3);

    // to_local: a particle's AMR cell to its patch's local index (a layout's, the first ghost
    //  node at 0); dx the mesh size. Throws if a particle moves a cell or more in dt
    void current(auto const& particles, auto& J, auto const& to_local,
                 std::array<double, dim> const& dx, double charge, double dt, double back = 1.,
                 double front = 1.) const;

    void charge(auto const& particles, auto& rho, auto const& to_local,
                std::array<double, dim> const& dx, double charge, double time_shift) const;
};
} // namespace plamn::core


namespace plamn::core::detail
{
template<std::size_t order>
struct EsirkepovShapes
{
    static constexpr std::size_t support = order + 1;
    // a displacement under a cell moves the shape's start by one node at most
    static constexpr std::size_t max_nodes = support + 1;

    struct Shape
    {
        int start;
        std::array<double, support> weights;
    };

    // the shapes at both ends along one direction, on nodes lo ... lo + nodes - 1
    struct Segment
    {
        int lo;
        int nodes;
        std::array<double, max_nodes> S0{}; // at the start
        std::array<double, max_nodes> dS{}; // at the end minus at the start
    };

    // the primal shape of a particle in local cell `cell` at delta moved by `shift` cells: the
    //  cell moved and the weights from the new delta alone, as mesh::Stencil::set
    static Shape shape(int const cell, double const delta, double const shift)
    {
        auto const pos   = delta + shift;
        auto const moved = std::floor(pos);
        auto const d     = pos - moved;
        auto const left  = mesh::start_left_shift<order, damn::core::Centering::primal>(d);
        Shape s;
        s.start = cell + static_cast<int>(moved) - left;
        mesh::Weights<order>::compute(d + left, s.weights);
        return s;
    }

    static Segment segment(Shape const& s0, Shape const& s1)
    {
        Segment seg;
        seg.lo        = std::min(s0.start, s1.start);
        seg.nodes     = std::max(s0.start, s1.start) - seg.lo + static_cast<int>(support);
        auto const o0 = s0.start - seg.lo;
        auto const o1 = s1.start - seg.lo;
        for (std::size_t k = 0; k < support; ++k)
        {
            seg.S0[o0 + k] = s0.weights[k];
            seg.dS[o0 + k] -= s0.weights[k];
            seg.dS[o1 + k] += s1.weights[k];
        }
        return seg;
    }

    // <S> over the segment at node i
    static double average(Segment const& s, int const i) { return s.S0[i] + 0.5 * s.dS[i]; }
    // <Sa Sb> at (i, j): shapes linear in time, S0a S0b + (dSa S0b + S0a dSb)/2 + dSa dSb/3
    static double average(Segment const& a, int const i, Segment const& b, int const j)
    {
        constexpr double third = 1. / 3.;
        return a.S0[i] * average(b, j) + a.dS[i] * (0.5 * b.S0[j] + third * b.dS[j]);
    }
};

// J_d(i+1/2) - J_d(i-1/2) = coef_d dS_d <the other directions' shapes>, summed along d from the
//  segment's first node; the last dual node of a range carries none (the shapes' sums are equal)
template<std::size_t order>
void esirkepov_deposit(std::array<typename EsirkepovShapes<order>::Segment, 1> const& seg,
                       std::array<double, 1> const& coef, double const qw, auto const& v, auto& J)
{
    using S        = EsirkepovShapes<order>;
    auto const& sx = seg[0];
    double running = 0.;
    for (int i = 0; i < sx.nodes; ++i)
    {
        std::array<std::uint32_t, 1> const x{static_cast<std::uint32_t>(sx.lo + i)};
        auto const avg = S::average(sx, i);
        J[1](x) += qw * v[1] * avg;
        J[2](x) += qw * v[2] * avg;
        if (i < sx.nodes - 1)
        {
            running += coef[0] * sx.dS[i];
            J[0](x) += running;
        }
    }
}

template<std::size_t order>
void esirkepov_deposit(std::array<typename EsirkepovShapes<order>::Segment, 2> const& seg,
                       std::array<double, 2> const& coef, double const qw, auto const& v, auto& J)
{
    using S              = EsirkepovShapes<order>;
    auto const& [sx, sy] = seg;
    std::array<double, S::max_nodes> running_x{}; // one per y node
    for (int i = 0; i < sx.nodes; ++i)
    {
        auto const x     = static_cast<std::uint32_t>(sx.lo + i);
        auto const avg_x = S::average(sx, i);
        double running_y = 0.;
        for (int j = 0; j < sy.nodes; ++j)
        {
            std::array<std::uint32_t, 2> const xy{x, static_cast<std::uint32_t>(sy.lo + j)};
            J[2](xy) += qw * v[2] * S::average(sx, i, sy, j);
            if (i < sx.nodes - 1)
            {
                running_x[j] += coef[0] * sx.dS[i] * S::average(sy, j);
                J[0](xy) += running_x[j];
            }
            if (j < sy.nodes - 1)
            {
                running_y += coef[1] * sy.dS[j] * avg_x;
                J[1](xy) += running_y;
            }
        }
    }
}

template<std::size_t order>
void esirkepov_deposit(std::array<typename EsirkepovShapes<order>::Segment, 3> const& seg,
                       std::array<double, 3> const& coef, double, auto const&, auto& J)
{
    using S                  = EsirkepovShapes<order>;
    auto const& [sx, sy, sz] = seg;
    // Jx's along x, one per (y, z) node; Jy's along y, one per z node
    std::array<std::array<double, S::max_nodes>, S::max_nodes> running_x{};
    for (int i = 0; i < sx.nodes; ++i)
    {
        auto const x = static_cast<std::uint32_t>(sx.lo + i);
        std::array<double, S::max_nodes> running_y{};
        for (int j = 0; j < sy.nodes; ++j)
        {
            auto const y     = static_cast<std::uint32_t>(sy.lo + j);
            auto const wz    = coef[2] * S::average(sx, i, sy, j);
            double running_z = 0.;
            for (int k = 0; k < sz.nodes; ++k)
            {
                std::array<std::uint32_t, 3> const xyz{x, y, static_cast<std::uint32_t>(sz.lo + k)};
                if (i < sx.nodes - 1)
                {
                    running_x[j][k] += coef[0] * sx.dS[i] * S::average(sy, j, sz, k);
                    J[0](xyz) += running_x[j][k];
                }
                if (j < sy.nodes - 1)
                {
                    running_y[k] += coef[1] * sy.dS[j] * S::average(sx, i, sz, k);
                    J[1](xyz) += running_y[k];
                }
                if (k < sz.nodes - 1)
                {
                    running_z += wz * sz.dS[k];
                    J[2](xyz) += running_z;
                }
            }
        }
    }
}
} // namespace plamn::core::detail


namespace plamn::core
{
template<std::size_t dim, std::size_t order>
void Esirkepov<dim, order>::current(auto const& particles, auto& J, auto const& to_local,
                                    std::array<double, dim> const& dx, double const charge,
                                    double const dt, double const back, double const front) const
{
    using S = detail::EsirkepovShapes<order>;
    assert(back + front <= 2.); // the displacement check: a segment of dt at most
    auto const half_dt  = 0.5 * dt;
    auto const duration = (back + front) * half_dt;
    for_each_particle(particles, [&](auto const& p) {
        auto const& v     = p.v();
        auto const& delta = p.delta();
        auto const cell   = to_local(damn::core::Point{p.iCell()});
        std::array<typename S::Segment, dim> seg;
        for (std::size_t d = 0; d < dim; ++d)
        {
            if (std::abs(v[d]) * dt >= dx[d])
                throw std::runtime_error("Esirkepov: a particle moves a cell or more along "
                                         + std::to_string(d) + " in dt");
            auto const shift = half_dt * v[d] / dx[d];
            auto const c     = static_cast<int>(cell[d]);
            auto const s0    = S::shape(c, delta[d], -back * shift);
            // at rest: the same shape, not one of another inlined copy an ulp apart
            seg[d] = S::segment(s0, shift == 0 ? s0 : S::shape(c, delta[d], front * shift));
            assert(seg[d].lo >= 0);
        }
        auto const qw = charge * p.weight();
        std::array<double, dim> coef; // J_d's jump per unit dS_d <...>
        for (std::size_t d = 0; d < dim; ++d)
            coef[d] = -qw * dx[d] / duration;
        detail::esirkepov_deposit<order>(seg, coef, qw, v, J);
    });
}

template<std::size_t dim, std::size_t order>
void Esirkepov<dim, order>::charge(auto const& particles, auto& rho, auto const& to_local,
                                   std::array<double, dim> const& dx, double const charge,
                                   double const time_shift) const
{
    using S = detail::EsirkepovShapes<order>;
    for_each_particle(particles, [&](auto const& p) {
        auto const& v     = p.v();
        auto const& delta = p.delta();
        auto const cell   = to_local(damn::core::Point{p.iCell()});
        std::array<typename S::Shape, dim> s;
        for (std::size_t d = 0; d < dim; ++d)
            s[d] = S::shape(static_cast<int>(cell[d]), delta[d], time_shift * v[d] / dx[d]);
        auto const qw = charge * p.weight();
        for (std::size_t ix = 0; ix < S::support; ++ix)
        {
            auto const xw = qw * s[0].weights[ix];
            auto const x  = static_cast<std::uint32_t>(s[0].start + static_cast<int>(ix));
            if constexpr (dim == 1)
                rho(std::array<std::uint32_t, 1>{x}) += xw;
            else
                for (std::size_t iy = 0; iy < S::support; ++iy)
                {
                    auto const xyw = xw * s[1].weights[iy];
                    auto const y   = static_cast<std::uint32_t>(s[1].start + static_cast<int>(iy));
                    if constexpr (dim == 2)
                        rho(std::array<std::uint32_t, 2>{x, y}) += xyw;
                    else
                        for (std::size_t iz = 0; iz < S::support; ++iz)
                            rho(std::array<std::uint32_t, 3>{
                                x, y,
                                static_cast<std::uint32_t>(s[2].start + static_cast<int>(iz))})
                                += xyw * s[2].weights[iz];
                }
        }
    });
}
} // namespace plamn::core

#endif /* PLAMN_CORE_NUMERICS_ESIRKEPOV_ESIRKEPOV_HPP */
