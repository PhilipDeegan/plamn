#ifndef PLAMN_CORE_NUMERICS_MESH_SCATTER_HPP
#define PLAMN_CORE_NUMERICS_MESH_SCATTER_HPP

// a particle's values through its stencil onto the fields of a spec: one walk of the stencil per
//  group of fused entries (doc/core/numerics/mesh_ops.md)

#include "plamn/core/utilities/fixed_fma.hpp"

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/operators.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace plamn::core::mesh
{

// node += a * b on a field: plain, fused (one rounding rule: utilities/fixed_fma.hpp); atomic, the
//  product rounded then added (an atomic add cannot fuse)
template<bool atomic>
struct FieldSink;

template<>
struct FieldSink<false>
{
    template<typename T>
    DAMN_ALWAYS_INLINE static void add(T& node, double const a, double const b) DAMN_ALL
    {
        node = mul_add(a, b, node);
    }
};

template<>
struct FieldSink<true>
{
    using Op = damn::core::Operators<double, true, true>;

    template<typename T>
    DAMN_ALWAYS_INLINE static void add(T& node, double const a, double const b) DAMN_ALL
    {
        Op{node} += a * b;
    }
};

namespace detail
{
    // the start and weights of the stencil along d for centering c
    template<auto c, std::size_t d>
    DAMN_ALWAYS_INLINE auto const& start_of(auto const& stencil) DAMN_ALL
    {
        return stencil.template start<c[d]>(d);
    }
    template<auto c, std::size_t d>
    DAMN_ALWAYS_INLINE auto const& weights_of(auto const& stencil) DAMN_ALL
    {
        return stencil.template weight<c[d]>(d);
    }

    template<auto c, std::size_t n>
    concept dims = c.size() == n;

    // node offset of the stencil's corner in a field of centering c
    template<auto c>
    DAMN_ALWAYS_INLINE std::size_t corner(auto const& field, auto const& stencil) DAMN_ALL
        requires dims<c, 1>
    {
        return &field(start_of<c, 0>(stencil)) - field.data();
    }
    template<auto c>
    DAMN_ALWAYS_INLINE std::size_t corner(auto const& field, auto const& stencil) DAMN_ALL
        requires dims<c, 2>
    {
        return &field(start_of<c, 0>(stencil), start_of<c, 1>(stencil)) - field.data();
    }
    template<auto c>
    DAMN_ALWAYS_INLINE std::size_t corner(auto const& field, auto const& stencil) DAMN_ALL
        requires dims<c, 3>
    {
        return &field(start_of<c, 0>(stencil), start_of<c, 1>(stencil), start_of<c, 2>(stencil))
               - field.data();
    }

    // a C ordered field's x and y strides (unused below the dimension)
    template<auto c>
    DAMN_ALWAYS_INLINE std::array<std::size_t, 2> strides(auto const&) DAMN_ALL
        requires dims<c, 1>
    {
        return {0, 0};
    }
    template<auto c>
    DAMN_ALWAYS_INLINE std::array<std::size_t, 2> strides(auto const& shape) DAMN_ALL
        requires dims<c, 2>
    {
        return {shape[1], 0};
    }
    template<auto c>
    DAMN_ALWAYS_INLINE std::array<std::size_t, 2> strides(auto const& shape) DAMN_ALL
        requires dims<c, 3>
    {
        return {shape[1] * shape[2], shape[2]};
    }

    // one entry at a node: the weight product so far times the last weight, then its factor's
    //  value at the particle (evaluated once a walk)
    template<typename Sink, bool has_factor>
    DAMN_ALWAYS_INLINE void node_add(auto& node, double const factor, double const w,
                                     double const last) DAMN_ALL
        requires has_factor
    {
        Sink::add(node, w * last, factor);
    }
    template<typename Sink, bool has_factor>
    DAMN_ALWAYS_INLINE void node_add(auto& node, double const, double const w,
                                     double const last) DAMN_ALL
        requires(not has_factor)
    {
        Sink::add(node, w, last);
    }

    // the entries K... (factors J...) at node at of their fields (nodes..., one each)
    template<typename Sink, typename Entries, std::size_t... K, std::size_t... J, typename... T>
    DAMN_ALWAYS_INLINE void write(std::index_sequence<K...>, std::index_sequence<J...>,
                                  auto const& factors, std::size_t const at, double const w,
                                  double const last, T* __restrict... nodes) DAMN_ALL
    {
        (node_add<Sink, std::tuple_element_t<K, Entries>::has_factor>(nodes[at], factors[J], w,
                                                                      last),
         ...);
    }

    // the entries' factors at the particle, before the walk: in it a field store may (for the
    //  compiler) change the particle, each would be reloaded at every node
    template<typename Entry>
    DAMN_ALWAYS_INLINE double factor_of(Entry const& entry, auto const& particle) DAMN_ALL
        requires Entry::has_factor
    {
        return entry.factor(particle);
    }
    template<typename Entry>
    DAMN_ALWAYS_INLINE double factor_of(Entry const&, auto const&) DAMN_ALL
        requires(not Entry::has_factor)
    {
        return 0.;
    }
    template<std::size_t... K>
    DAMN_ALWAYS_INLINE auto factors(std::index_sequence<K...>, auto const& entries,
                                    auto const& particle) DAMN_ALL
    {
        return std::array<double, sizeof...(K)>{factor_of(std::get<K>(entries), particle)...};
    }

    // the nodes of a walk, ((base Wx) Wy) Wz at each (the last product in the sink). No lambdas
    //  per node: always_inline does not reach them, they would be a call per node
    template<typename Sink, typename Entries, auto c, typename K, typename J, typename... T>
    DAMN_ALWAYS_INLINE void nodes_of(K const k, J const j, auto const& f, auto const& stencil,
                                     double const base, std::array<std::size_t, 2> const,
                                     T* __restrict... nodes) DAMN_ALL
        requires dims<c, 1>
    {
        auto const& xw = weights_of<c, 0>(stencil);
        for (std::size_t ix = 0; ix < xw.size(); ++ix)
            write<Sink, Entries>(k, j, f, ix, base, xw[ix], nodes...);
    }
    template<typename Sink, typename Entries, auto c, typename K, typename J, typename... T>
    DAMN_ALWAYS_INLINE void nodes_of(K const k, J const j, auto const& f, auto const& stencil,
                                     double const base, std::array<std::size_t, 2> const st,
                                     T* __restrict... nodes) DAMN_ALL
        requires dims<c, 2>
    {
        auto const& xw = weights_of<c, 0>(stencil);
        auto const& yw = weights_of<c, 1>(stencil);
        for (std::size_t ix = 0; ix < xw.size(); ++ix)
        {
            auto const line = ix * st[0];
            auto const x    = base * xw[ix];
            for (std::size_t iy = 0; iy < yw.size(); ++iy)
                write<Sink, Entries>(k, j, f, line + iy, x, yw[iy], nodes...);
        }
    }
    template<typename Sink, typename Entries, auto c, typename K, typename J, typename... T>
    DAMN_ALWAYS_INLINE void nodes_of(K const k, J const j, auto const& f, auto const& stencil,
                                     double const base, std::array<std::size_t, 2> const st,
                                     T* __restrict... nodes) DAMN_ALL
        requires dims<c, 3>
    {
        auto const& xw = weights_of<c, 0>(stencil);
        auto const& yw = weights_of<c, 1>(stencil);
        auto const& zw = weights_of<c, 2>(stencil);
        for (std::size_t ix = 0; ix < xw.size(); ++ix)
        {
            auto const x = base * xw[ix];
            for (std::size_t iy = 0; iy < yw.size(); ++iy)
            {
                auto const line = ix * st[0] + iy * st[1];
                auto const xy   = x * yw[iy];
                for (std::size_t iz = 0; iz < zw.size(); ++iz)
                    write<Sink, Entries>(k, j, f, line + iz, xy, zw[iz], nodes...);
            }
        }
    }

    // the walk of the group entry i leads (its members m...), all of centering c and scale base:
    //  their fields from the leader's corner, with its strides (one centering: one shape)
    template<typename Sink, typename Spec_t, std::size_t i, std::size_t... m>
    DAMN_ALWAYS_INLINE void group(std::index_sequence<m...>, auto const& entries,
                                  auto const& stencil, auto const& particle, double const coef,
                                  auto& fields) DAMN_ALL
    {
        constexpr auto members = Spec_t::template members<i>();
        auto constexpr c       = Spec_t::template Entry<i>::centering;
        auto constexpr k       = std::index_sequence<members.first[m]...>{};
        auto& lead             = std::get<i>(fields);
        auto const offset      = corner<c>(lead, stencil);
        assert(((std::get<members.first[m]>(fields).shape() == lead.shape()) and ...));
        nodes_of<Sink, typename Spec_t::Entries_t, c>(
            k, std::make_index_sequence<sizeof...(m)>{}, factors(k, entries, particle), stencil,
            std::get<i>(entries).scale(particle, coef), strides<c>(lead.shape()),
            (std::get<members.first[m]>(fields).data() + offset)...);
    }

    template<typename Sink, typename Spec_t, std::size_t i>
    DAMN_ALWAYS_INLINE void lead(auto const& entries, auto const& stencil, auto const& particle,
                                 double const coef, auto& fields) DAMN_ALL
        requires(Spec_t::template leads<i>())
    {
        group<Sink, Spec_t, i>(std::make_index_sequence<Spec_t::template members<i>().second>{},
                               entries, stencil, particle, coef, fields);
    }
    template<typename Sink, typename Spec_t, std::size_t i>
    DAMN_ALWAYS_INLINE void lead(auto const&, auto const&, auto const&, double const,
                                 auto&) DAMN_ALL
        requires(not Spec_t::template leads<i>()) // walked with the entry it fuses with
    {
    }

    template<typename Sink, typename Spec_t, std::size_t... i>
    DAMN_ALWAYS_INLINE void scatter(std::index_sequence<i...>, auto const& entries,
                                    auto const& stencil, auto const& particle, double const coef,
                                    auto& fields) DAMN_ALL
    {
        (lead<Sink, Spec_t, i>(entries, stencil, particle, coef, fields), ...);
    }
} // namespace detail


// the particle through stencil (set for the spec's centerings) onto fields, in the spec's order
template<typename Sink = FieldSink<false>, typename Spec_t>
DAMN_ALWAYS_INLINE void scatter(Spec_t const&, auto const& stencil, auto const& particle,
                                double const coef, auto&&... fields) DAMN_ALL
{
    static_assert(sizeof...(fields) == Spec_t::size);
    typename Spec_t::Entries_t const entries{};
    auto fs = std::forward_as_tuple(fields...);
    detail::scatter<Sink, Spec_t>(std::make_index_sequence<Spec_t::size>{}, entries, stencil,
                                  particle, coef, fs);
}

} // namespace plamn::core::mesh

#endif // PLAMN_CORE_NUMERICS_MESH_SCATTER_HPP
