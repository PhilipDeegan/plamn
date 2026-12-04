#ifndef PLAMN_CORE_NUMERICS_MESH_GATHER_HPP
#define PLAMN_CORE_NUMERICS_MESH_GATHER_HPP

// the fields of a spec at a particle through its stencil: per field sum_x(sum_y(sum_z f Wz) Wy) Wx,
//  each term fused with its sum (utilities/fixed_fma.hpp), the transpose of scatter
//  (doc/core/numerics/mesh_ops.md)

#include "plamn/core/numerics/mesh/scatter.hpp"
#include "plamn/core/utilities/fixed_fma.hpp"

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"

#include <array>
#include <cstddef>
#include <tuple>
#include <utility>

namespace plamn::core::mesh
{
namespace detail
{
    template<auto c>
    DAMN_ALWAYS_INLINE double gather_one(auto const& field, auto const& stencil) DAMN_ALL
    {
        auto constexpr dim = c.size();
        auto const& xw     = weights_of<c, 0>(stencil);
        if constexpr (dim == 1)
        {
            auto const x0 = start_of<c, 0>(stencil);
            double out    = 0.;
            for (std::size_t ix = 0; ix < xw.size(); ++ix)
                out = mul_add(field(x0 + ix), xw[ix], out);
            return out;
        }
        else if constexpr (dim == 2)
        {
            auto const& yw            = weights_of<c, 1>(stencil);
            std::size_t const xStride = field.shape()[1];
            auto const* const at      = field.data() + corner<c>(field, stencil);
            double out                = 0.;
            for (std::size_t ix = 0; ix < xw.size(); ++ix)
            {
                auto const* line = at + ix * xStride;
                double y         = 0.;
                for (std::size_t iy = 0; iy < yw.size(); ++iy)
                    y = mul_add(line[iy], yw[iy], y);
                out = mul_add(y, xw[ix], out);
            }
            return out;
        }
        else
        {
            auto const& yw            = weights_of<c, 1>(stencil);
            auto const& zw            = weights_of<c, 2>(stencil);
            auto const& shape         = field.shape();
            std::size_t const yStride = shape[2];
            std::size_t const xStride = shape[1] * yStride;
            auto const* const at      = field.data() + corner<c>(field, stencil);
            double out                = 0.;
            for (std::size_t ix = 0; ix < xw.size(); ++ix)
            {
                double y = 0.;
                for (std::size_t iy = 0; iy < yw.size(); ++iy)
                {
                    auto const* line = at + ix * xStride + iy * yStride;
                    double z         = 0.;
                    for (std::size_t iz = 0; iz < zw.size(); ++iz)
                        z = mul_add(line[iz], zw[iz], z);
                    y = mul_add(z, yw[iy], y);
                }
                out = mul_add(y, xw[ix], out);
            }
            return out;
        }
    }
} // namespace detail

namespace detail
{
    template<typename Spec_t, std::size_t... i>
    DAMN_ALWAYS_INLINE auto gather(std::index_sequence<i...>, auto const& stencil,
                                   auto const& fields) DAMN_ALL
    {
        return std::array<double, Spec_t::size>{
            gather_one<Spec_t::template Entry<i>::centering>(std::get<i>(fields), stencil)...};
    }
} // namespace detail

// the values of fields at the particle whose stencil (set for the spec's centerings) is given, in
//  the spec's order
template<typename Spec_t>
DAMN_ALWAYS_INLINE auto gather(Spec_t const&, auto const& stencil, auto const&... fields) DAMN_ALL
{
    static_assert(sizeof...(fields) == Spec_t::size);
    return detail::gather<Spec_t>(std::make_index_sequence<Spec_t::size>{}, stencil,
                                  std::forward_as_tuple(fields...));
}

} // namespace plamn::core::mesh

#endif // PLAMN_CORE_NUMERICS_MESH_GATHER_HPP
