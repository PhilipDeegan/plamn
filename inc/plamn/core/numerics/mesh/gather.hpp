#ifndef PLAMN_CORE_NUMERICS_MESH_GATHER_HPP
#define PLAMN_CORE_NUMERICS_MESH_GATHER_HPP

// the fields of a spec at a particle through its stencil: per field sum_x(sum_y(sum_z f Wz) Wy) Wx,
//  each term fused with its sum (damn/core/math/fixed_fma.hpp), the transpose of scatter
//  (doc/core/numerics/mesh_ops.md)

#include "plamn/core/numerics/mesh/scatter.hpp"

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/math/fixed_fma.hpp"

#include <array>
#include <cstddef>
#include <tuple>
#include <utility>

namespace plamn::core::mesh
{
// the values of fields at the particle whose stencil (set for the spec's centerings) is given, in
//  the spec's order
template<typename Spec_t>
auto gather(Spec_t const& spec, auto const& stencil, auto const&... fields) DAMN_ALL;
} // namespace plamn::core::mesh


namespace plamn::core::mesh::detail
{
template<auto c>
double gather_one(auto const& field, auto const& stencil)
    requires(dims<c, 1>)
DAMN_ALL;
template<auto c>
double gather_one(auto const& field, auto const& stencil)
    requires(dims<c, 2>)
DAMN_ALL;
template<auto c>
double gather_one(auto const& field, auto const& stencil)
    requires(dims<c, 3>)
DAMN_ALL;

template<typename Spec_t, std::size_t... i>
auto gather(std::index_sequence<i...>, auto const& stencil, auto const& fields) DAMN_ALL;
} // namespace plamn::core::mesh::detail


namespace plamn::core::mesh
{
template<typename Spec_t>
DAMN_ALWAYS_INLINE auto gather(Spec_t const&, auto const& stencil, auto const&... fields) DAMN_ALL
{
    static_assert(sizeof...(fields) == Spec_t::size);
    return detail::gather<Spec_t>(std::make_index_sequence<Spec_t::size>{}, stencil,
                                  std::forward_as_tuple(fields...));
}
} // namespace plamn::core::mesh


namespace plamn::core::mesh::detail
{
template<auto c>
DAMN_ALWAYS_INLINE double gather_one(auto const& field, auto const& stencil)
    requires(dims<c, 1>)
DAMN_ALL
{
    auto const& xw = weights_of<c, 0>(stencil);
    auto const x0  = start_of<c, 0>(stencil);
    double out     = 0.;
    for (std::size_t ix = 0; ix < xw.size(); ++ix)
        out = damn::core::mul_add(field(x0 + ix), xw[ix], out);
    return out;
}
template<auto c>
DAMN_ALWAYS_INLINE double gather_one(auto const& field, auto const& stencil)
    requires(dims<c, 2>)
DAMN_ALL
{
    auto const& xw       = weights_of<c, 0>(stencil);
    auto const& yw       = weights_of<c, 1>(stencil);
    auto const st        = strides<c>(field.shape());
    auto const* const at = field.data() + corner<c>(field, stencil);
    double out           = 0.;
    for (std::size_t ix = 0; ix < xw.size(); ++ix)
    {
        auto const* line = at + ix * st[0];
        double y         = 0.;
        for (std::size_t iy = 0; iy < yw.size(); ++iy)
            y = damn::core::mul_add(line[iy], yw[iy], y);
        out = damn::core::mul_add(y, xw[ix], out);
    }
    return out;
}
template<auto c>
DAMN_ALWAYS_INLINE double gather_one(auto const& field, auto const& stencil)
    requires(dims<c, 3>)
DAMN_ALL
{
    auto const& xw       = weights_of<c, 0>(stencil);
    auto const& yw       = weights_of<c, 1>(stencil);
    auto const& zw       = weights_of<c, 2>(stencil);
    auto const st        = strides<c>(field.shape());
    auto const* const at = field.data() + corner<c>(field, stencil);
    double out           = 0.;
    for (std::size_t ix = 0; ix < xw.size(); ++ix)
    {
        double y = 0.;
        for (std::size_t iy = 0; iy < yw.size(); ++iy)
        {
            auto const* line = at + ix * st[0] + iy * st[1];
            double z         = 0.;
            for (std::size_t iz = 0; iz < zw.size(); ++iz)
                z = damn::core::mul_add(line[iz], zw[iz], z);
            y = damn::core::mul_add(z, yw[iy], y);
        }
        out = damn::core::mul_add(y, xw[ix], out);
    }
    return out;
}

template<typename Spec_t, std::size_t... i>
DAMN_ALWAYS_INLINE auto gather(std::index_sequence<i...>, auto const& stencil,
                               auto const& fields) DAMN_ALL
{
    return std::array<double, Spec_t::size>{
        gather_one<Spec_t::template Entry<i>::centering>(std::get<i>(fields), stencil)...};
}
} // namespace plamn::core::mesh::detail

#endif // PLAMN_CORE_NUMERICS_MESH_GATHER_HPP
