#ifndef PLAMN_CORE_NUMERICS_CONSTRAINED_TRANSPORT_HALL_ELECTRIC_FIELD_HPP
#define PLAMN_CORE_NUMERICS_CONSTRAINED_TRANSPORT_HALL_ELECTRIC_FIELD_HPP

// the Hall electric field (J x B) / rho on the Yee edges, energy neutral: each product J_a B_b
//  formed on the face storing B_b, then averaged to the edge, so the two components B_b enters
//  share one coefficient B_b / rho and their work on J cancels (sum over the edges of J.E_hall
//  is 0). Part of MHD's non ideal E (mhd_time_integrator.hpp), added to the constrained
//  transport E and to the faces' energy fluxes

#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/models/quantities/mhd_quantities.hpp"

#include <array>
#include <cstddef>
#include <type_traits>

namespace plamn::core
{
namespace detail
{
    // a function of a point as project's field
    template<std::size_t dim, typename Fn>
    struct PointFn
    {
        static constexpr std::size_t dimension = dim;
        using type                             = double;
        Fn fn;
        double operator()(auto const& i) const { return fn(i); }
    };

    using S = MHDQuantity::Scalar;
    template<std::size_t c>
    auto constexpr J_qty = std::array{S::Jx, S::Jy, S::Jz}[c];
    template<std::size_t c>
    auto constexpr B_qty = std::array{S::Bx, S::By, S::Bz}[c];
    template<std::size_t c>
    auto constexpr E_qty = std::array{S::Ex, S::Ey, S::Ez}[c];

    // the term J_a B_b / rho of (J x B)_dst at the E_dst edge i: on the B_b faces, then
    //  projected to the edge
    template<std::size_t dst, std::size_t a, std::size_t b>
    double jb_over_rho(auto const& J, auto const& B, auto const& rho, auto const& i)
    {
        auto const on_face = [&](auto const& q) {
            auto const ja = project<J_qty<a>, B_qty<b>>(J[a], q);
            auto const r  = project<S::rho, B_qty<b>>(rho, q);
            return ja * B[b](q) / r;
        };
        using Fn = PointFn<std::decay_t<decltype(rho)>::dimension, decltype(on_face)>;
        return project<B_qty<b>, E_qty<dst>>(Fn{on_face}, i);
    }
} // namespace detail

// E_c of the Hall field at its edge i: (J_a B_b - J_b B_a) / rho, (c, a, b) cyclic
template<std::size_t c>
double hall_E(auto const& J, auto const& B, auto const& rho, auto const& i)
{
    auto constexpr static a = (c + 1) % 3;
    auto constexpr static b = (c + 2) % 3;
    return detail::jb_over_rho<c, a, b>(J, B, rho, i) - detail::jb_over_rho<c, b, a>(J, B, rho, i);
}

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_CONSTRAINED_TRANSPORT_HALL_ELECTRIC_FIELD_HPP
