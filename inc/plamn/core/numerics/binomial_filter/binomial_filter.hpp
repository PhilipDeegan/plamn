#ifndef PLAMN_CORE_NUMERICS_BINOMIAL_FILTER_BINOMIAL_FILTER_HPP
#define PLAMN_CORE_NUMERICS_BINOMIAL_FILTER_BINOMIAL_FILTER_HPP

#include "plamn/core/numerics/differential_operators.hpp"

#include "damn/core/memory/scratch.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>

// one pass of the binomial filter (1/4, 1/2, 1/4) in every direction on a field's domain, its own
//  centering: doc/core/numerics/binomial_filter.md

namespace plamn::core
{
// f(ijk) <- sum_{a,b,c in -1,0,1} w_a w_b w_c f(ijk + (a, b, c)), w = (1/4, 1/2, 1/4), on the
//  field's domain box; reads one ghost layer each side (edges, corners), writes the domain only:
//  its ghosts are filled again before the next pass. Host memory
struct BinomialFilter
{
    template<typename Layout>
    void operator()(Layout const& layout, auto& field) const;

    // each component of a vector field
    template<typename Layout, typename VecField>
        requires requires(VecField& v) { v[2]; }
    void on_components(Layout const& layout, VecField& vecfield) const
    {
        for (std::size_t c = 0; c < 3; ++c)
            (*this)(layout, vecfield[c]);
    }
};
} // namespace plamn::core


namespace plamn::core::detail
{
using FilterNodes_t = std::array<std::size_t, 3>;

// dst = (1/4, 1/2, 1/4) of src along the direction of stride, on the nodes from ... to
//  (inclusive), indices padded to three directions at the front, the last contiguous
inline void binomial_sweep(double const* const src, double* const dst, FilterNodes_t const& from,
                           FilterNodes_t const& to, FilterNodes_t const& strides,
                           std::size_t const stride)
{
    for (auto i = from[0]; i <= to[0]; ++i)
        for (auto j = from[1]; j <= to[1]; ++j)
        {
            auto const row = i * strides[0] + j * strides[1];
            for (auto k = from[2]; k <= to[2]; ++k)
            {
                auto const n = row + k;
                dst[n]       = 0.25 * src[n - stride] + 0.5 * src[n] + 0.25 * src[n + stride];
            }
        }
}
} // namespace plamn::core::detail


namespace plamn::core
{
// the tensor product as one sweep per direction: a sweep along d covers the domain along d and the
//  directions swept, one more node each side along the directions still to sweep, so the last
//  sweep reads filtered ghost rows. The intermediate sweeps in scratch
template<typename Layout>
void BinomialFilter::operator()(Layout const& layout, auto& field) const
{
    auto constexpr dim = Layout::dimension;
    auto constexpr pad = 3 - dim;
    auto const domain  = local_domain_box(layout.cells, centering_of<dim>(field),
                                          Layout::options.field_ghost_width);
    detail::FilterNodes_t nodes{1, 1, 1}, lo{0, 0, 0}, hi{0, 0, 0};
    for (std::size_t d = 0; d < dim; ++d)
    {
        nodes[pad + d] = field.shape()[d];
        lo[pad + d]    = domain.lower[d];
        hi[pad + d]    = domain.upper[d];
        assert(lo[pad + d] >= 1 and hi[pad + d] + 1 < nodes[pad + d]);
    }
    detail::FilterNodes_t const strides{nodes[1] * nodes[2], nodes[2], 1};

    auto const size = field.size();
    damn::core::Scratch<double> scratch{(dim == 3 ? 2 : 1) * size};
    auto* const buffers = scratch.data();

    double const* src = field.data();
    if constexpr (dim == 1) // the one sweep writes the field: it reads a copy
    {
        std::copy(field.data(), field.data() + size, buffers);
        src = buffers;
    }
    for (std::size_t d = 0; d < dim; ++d)
    {
        double* const dst = d == dim - 1 ? field.data() : buffers + (d % 2) * size;
        auto from = lo, to = hi;
        for (std::size_t e = d + 1; e < dim; ++e)
        {
            --from[pad + e];
            ++to[pad + e];
        }
        detail::binomial_sweep(src, dst, from, to, strides, strides[pad + d]);
        src = dst;
    }
}
} // namespace plamn::core

#endif /* PLAMN_CORE_NUMERICS_BINOMIAL_FILTER_BINOMIAL_FILTER_HPP */
