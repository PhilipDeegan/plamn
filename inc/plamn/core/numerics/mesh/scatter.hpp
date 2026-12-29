#ifndef PLAMN_CORE_NUMERICS_MESH_SCATTER_HPP
#define PLAMN_CORE_NUMERICS_MESH_SCATTER_HPP

// a particle's values through its stencil onto the fields of a spec: one walk of the stencil per
//  group of fused entries (doc/core/numerics/mesh_ops.md)

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/math/fixed_fma.hpp"
#include "damn/core/operators.hpp"

#include "mkn/kul/lang/cpp/compiler/def/unroll_loop.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>
// IWYU pragma: no_include <emmintrin.h>

// order 1's last direction pair in one packed fma per field (x86 host with FMA): line_of
#if defined(__FMA__) and (defined(__x86_64__) or defined(__i386__)) and not defined(__CUDA_ARCH__) \
    and not defined(__HIP_DEVICE_COMPILE__)
#define PLAMN_MESH_PAIR_FMA 1
#include <immintrin.h> // IWYU pragma: keep (__m128d, _mm_*: x86 with FMA only)
#else
#define PLAMN_MESH_PAIR_FMA 0
#endif

namespace plamn::core::mesh
{
// node += a * b on a field: plain, fused (one rounding rule: damn/core/math/fixed_fma.hpp);
//  atomic, the product rounded then added (an atomic add cannot fuse)
template<bool atomic>
struct FieldSink;

template<>
struct FieldSink<false>
{
    template<typename T>
    static void add(T& node, double const a, double const b) DAMN_ALL;
};

template<>
struct FieldSink<true>
{
    using Op = damn::core::Operators<double, true, true>;

    template<typename T>
    static void add(T& node, double const a, double const b) DAMN_ALL;
};

// the particle through stencil (set for the spec's centerings) onto fields, in the spec's order
template<typename Sink = FieldSink<false>, typename Spec_t>
void scatter(Spec_t const& spec, auto const& stencil, auto const& particle, double const coef,
             auto&&... fields) DAMN_ALL;

} // namespace plamn::core::mesh


namespace plamn::core::mesh::detail
{
// line_of's packed pair: PLAMN_MESH_PAIR_FMA
inline constexpr bool pair_fma = PLAMN_MESH_PAIR_FMA == 1;

template<auto c, std::size_t n>
concept dims = c.size() == n;

// the start and weights of the stencil along d for centering c
template<auto c, std::size_t d>
auto const& start_of(auto const& stencil) DAMN_ALL;
template<auto c, std::size_t d>
auto const& weights_of(auto const& stencil) DAMN_ALL;

// node offset of the stencil's corner in a field of centering c
template<auto c>
std::size_t corner(auto const& field, auto const& stencil)
    requires(dims<c, 1>)
DAMN_ALL;
template<auto c>
std::size_t corner(auto const& field, auto const& stencil)
    requires(dims<c, 2>)
DAMN_ALL;
template<auto c>
std::size_t corner(auto const& field, auto const& stencil)
    requires(dims<c, 3>)
DAMN_ALL;

// a C ordered field's x and y strides (unused below the dimension)
template<auto c>
std::array<std::size_t, 2> strides(auto const& shape)
    requires(dims<c, 1>)
DAMN_ALL;
template<auto c>
std::array<std::size_t, 2> strides(auto const& shape)
    requires(dims<c, 2>)
DAMN_ALL;
template<auto c>
std::array<std::size_t, 2> strides(auto const& shape)
    requires(dims<c, 3>)
DAMN_ALL;

// one entry at a node: the weight product so far times the last weight, then its factor's
//  value at the particle (evaluated once a walk)
template<typename Sink, bool has_factor>
void node_add(auto& node, double const factor, double const w, double const last)
    requires(has_factor)
DAMN_ALL;
template<typename Sink, bool has_factor>
void node_add(auto& node, double const factor, double const w, double const last)
    requires(not has_factor)
DAMN_ALL;

// the entries K... (factors J...) at node at of their fields (nodes..., one each)
template<typename Sink, typename Entries, std::size_t... K, std::size_t... J, typename... T>
void write(std::index_sequence<K...>, std::index_sequence<J...>, auto const& factors,
           std::size_t const at, double const w, double const last,
           T* __restrict... nodes) DAMN_ALL;

// the entries' factors at the particle, before the walk: in it a field store may (for the
//  compiler) change the particle, each would be reloaded at every node
template<typename Entry>
double factor_of(Entry const& entry, auto const& particle)
    requires(Entry::has_factor)
DAMN_ALL;
template<typename Entry>
double factor_of(Entry const& entry, auto const& particle)
    requires(not Entry::has_factor)
DAMN_ALL;
template<std::size_t... K>
auto factors(std::index_sequence<K...>, auto const& entries, auto const& particle) DAMN_ALL;

// the nodes of a walk, ((base Wx) Wy) Wz at each (the last product in the sink). No lambdas
//  per node: always_inline does not reach them, they would be a call per node
template<typename Sink, typename Entries, auto c, typename K, typename J, typename... T>
void nodes_of(K const k, J const j, auto const& f, auto const& stencil, double const base,
              std::array<std::size_t, 2> const st, T* __restrict... nodes)
    requires(dims<c, 1>)
DAMN_ALL;
template<typename Sink, typename Entries, auto c, typename K, typename J, typename... T>
void nodes_of(K const k, J const j, auto const& f, auto const& stencil, double const base,
              std::array<std::size_t, 2> const st, T* __restrict... nodes)
    requires(dims<c, 2>)
DAMN_ALL;
template<typename Sink, typename Entries, auto c, typename K, typename J, typename... T>
void nodes_of(K const k, J const j, auto const& f, auto const& stencil, double const base,
              std::array<std::size_t, 2> const st, T* __restrict... nodes)
    requires(dims<c, 3>)
DAMN_ALL;

// one line of a walk, along the last direction from node at: node by node, or (order 1, a plain
//  field sink, PLAMN_MESH_PAIR_FMA) both nodes of each field in one packed fma, lane by lane the
//  node's own (the weights are not loaded as a pair once inlined: the compiler leaves the nodes
//  scalar)
template<typename Sink, typename Entries, typename K, typename J, std::size_t n, typename... T>
void line_of(K const k, J const j, auto const& f, std::size_t const at, double const base,
             std::array<double, n> const& weights, T* __restrict... nodes) DAMN_ALL;
#if PLAMN_MESH_PAIR_FMA
template<typename Sink, typename Entries, typename K, typename J, typename... T>
void line_of(K const k, J const j, auto const& f, std::size_t const at, double const base,
             std::array<double, 2> const& weights, T* __restrict... nodes)
    requires(pair_fma
             and std::is_same_v<Sink, FieldSink<false>> and (std::is_same_v<T, double> and ...));
#endif

// the fields of a walk are distinct: they are written through restrict pointers
template<std::size_t n>
constexpr bool distinct(std::array<void const*, n> const& data) DAMN_ALL;
// shapes compared element by element: std::array's == is a memcmp, which device code lacks
constexpr bool same_shape(auto const& a, auto const& b) DAMN_ALL;

// the walk of the group entry i leads (its members m...), all of centering c and scale base:
//  their fields from the leader's corner, with its strides (one centering: one shape)
template<typename Sink, typename Spec_t, std::size_t i, std::size_t... m>
void group(std::index_sequence<m...>, auto const& entries, auto const& stencil,
           auto const& particle, double const coef, auto& fields) DAMN_ALL;

template<typename Sink, typename Spec_t, std::size_t i>
void lead(auto const& entries, auto const& stencil, auto const& particle, double const coef,
          auto& fields)
    requires(Spec_t::template leads<i>())
DAMN_ALL;
template<typename Sink, typename Spec_t, std::size_t i>
void lead(auto const& entries, auto const& stencil, auto const& particle, double const coef,
          auto& fields)
    requires(not Spec_t::template leads<i>())
DAMN_ALL; // walked with the entry it fuses with

template<typename Sink, typename Spec_t, std::size_t... i>
void scatter(std::index_sequence<i...>, auto const& entries, auto const& stencil,
             auto const& particle, double const coef, auto& fields) DAMN_ALL;

} // namespace plamn::core::mesh::detail


namespace plamn::core::mesh
{
template<typename T>
DAMN_ALWAYS_INLINE void FieldSink<false>::add(T& node, double const a, double const b) DAMN_ALL
{
    node = damn::core::mul_add(a, b, node);
}

template<typename T>
DAMN_ALWAYS_INLINE void FieldSink<true>::add(T& node, double const a, double const b) DAMN_ALL
{
    Op{node} += a * b;
}

template<typename Sink, typename Spec_t>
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


namespace plamn::core::mesh::detail
{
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

template<auto c>
DAMN_ALWAYS_INLINE std::size_t corner(auto const& field, auto const& stencil)
    requires(dims<c, 1>)
DAMN_ALL
{
    return &field(start_of<c, 0>(stencil)) - field.data();
}
template<auto c>
DAMN_ALWAYS_INLINE std::size_t corner(auto const& field, auto const& stencil)
    requires(dims<c, 2>)
DAMN_ALL
{
    return &field(start_of<c, 0>(stencil), start_of<c, 1>(stencil)) - field.data();
}
template<auto c>
DAMN_ALWAYS_INLINE std::size_t corner(auto const& field, auto const& stencil)
    requires(dims<c, 3>)
DAMN_ALL
{
    return &field(start_of<c, 0>(stencil), start_of<c, 1>(stencil), start_of<c, 2>(stencil))
           - field.data();
}

template<auto c>
DAMN_ALWAYS_INLINE std::array<std::size_t, 2> strides(auto const&)
    requires(dims<c, 1>)
DAMN_ALL
{
    return {0, 0};
}
template<auto c>
DAMN_ALWAYS_INLINE std::array<std::size_t, 2> strides(auto const& shape)
    requires(dims<c, 2>)
DAMN_ALL
{
    return {shape[1], 0};
}
template<auto c>
DAMN_ALWAYS_INLINE std::array<std::size_t, 2> strides(auto const& shape)
    requires(dims<c, 3>)
DAMN_ALL
{
    return {shape[1] * shape[2], shape[2]};
}

template<typename Sink, bool has_factor>
DAMN_ALWAYS_INLINE void node_add(auto& node, double const factor, double const w, double const last)
    requires(has_factor)
DAMN_ALL
{
    Sink::add(node, w * last, factor);
}
template<typename Sink, bool has_factor>
DAMN_ALWAYS_INLINE void node_add(auto& node, double const, double const w, double const last)
    requires(not has_factor)
DAMN_ALL
{
    Sink::add(node, w, last);
}

template<typename Sink, typename Entries, std::size_t... K, std::size_t... J, typename... T>
DAMN_ALWAYS_INLINE void write(std::index_sequence<K...>, std::index_sequence<J...>,
                              auto const& factors, std::size_t const at, double const w,
                              double const last, T* __restrict... nodes) DAMN_ALL
{
    (node_add<Sink, std::tuple_element_t<K, Entries>::has_factor>(nodes[at], factors[J], w, last),
     ...);
}

template<typename Entry>
DAMN_ALWAYS_INLINE double factor_of(Entry const& entry, auto const& particle)
    requires(Entry::has_factor)
DAMN_ALL
{
    return entry.factor(particle);
}
template<typename Entry>
DAMN_ALWAYS_INLINE double factor_of(Entry const&, auto const&)
    requires(not Entry::has_factor)
DAMN_ALL
{
    return 0.;
}
template<std::size_t... K>
DAMN_ALWAYS_INLINE auto factors(std::index_sequence<K...>, auto const& entries,
                                auto const& particle) DAMN_ALL
{
    return std::array<double, sizeof...(K)>{factor_of(std::get<K>(entries), particle)...};
}

template<typename Sink, typename Entries, auto c, typename K, typename J, typename... T>
DAMN_ALWAYS_INLINE void nodes_of(K const k, J const j, auto const& f, auto const& stencil,
                                 double const base, std::array<std::size_t, 2> const,
                                 T* __restrict... nodes)
    requires(dims<c, 1>)
DAMN_ALL
{
    auto const& xw = weights_of<c, 0>(stencil);
    MKN_KUL_UNROLL_LOOP(8)
    for (std::size_t ix = 0; ix < xw.size(); ++ix)
        write<Sink, Entries>(k, j, f, ix, base, xw[ix], nodes...);
}
template<typename Sink, typename Entries, auto c, typename K, typename J, typename... T>
DAMN_ALWAYS_INLINE void nodes_of(K const k, J const j, auto const& f, auto const& stencil,
                                 double const base, std::array<std::size_t, 2> const st,
                                 T* __restrict... nodes)
    requires(dims<c, 2>)
DAMN_ALL
{
    auto const& xw = weights_of<c, 0>(stencil);
    auto const& yw = weights_of<c, 1>(stencil);
    MKN_KUL_UNROLL_LOOP(8)
    for (std::size_t ix = 0; ix < xw.size(); ++ix)
    {
        line_of<Sink, Entries>(k, j, f, ix * st[0], base * xw[ix], yw, nodes...);
    }
}
template<typename Sink, typename Entries, auto c, typename K, typename J, typename... T>
DAMN_ALWAYS_INLINE void nodes_of(K const k, J const j, auto const& f, auto const& stencil,
                                 double const base, std::array<std::size_t, 2> const st,
                                 T* __restrict... nodes)
    requires(dims<c, 3>)
DAMN_ALL
{
    auto const& xw = weights_of<c, 0>(stencil);
    auto const& yw = weights_of<c, 1>(stencil);
    auto const& zw = weights_of<c, 2>(stencil);
    MKN_KUL_UNROLL_LOOP(8)
    for (std::size_t ix = 0; ix < xw.size(); ++ix)
    {
        auto const x = base * xw[ix];
        MKN_KUL_UNROLL_LOOP(8)
        for (std::size_t iy = 0; iy < yw.size(); ++iy)
        {
            line_of<Sink, Entries>(k, j, f, ix * st[0] + iy * st[1], x * yw[iy], zw, nodes...);
        }
    }
}

template<typename Sink, typename Entries, typename K, typename J, std::size_t n, typename... T>
DAMN_ALWAYS_INLINE void line_of(K const k, J const j, auto const& f, std::size_t const at,
                                double const base, std::array<double, n> const& weights,
                                T* __restrict... nodes) DAMN_ALL
{
    MKN_KUL_UNROLL_LOOP(8)
    for (std::size_t i = 0; i < n; ++i)
        write<Sink, Entries>(k, j, f, at + i, base, weights[i], nodes...);
}

#if PLAMN_MESH_PAIR_FMA
// a pair of nodes: node = fma(w, last, node), or fma(w last, factor, node) (node_add's, per lane)
template<bool has_factor>
DAMN_ALWAYS_INLINE void pair_add(double* const node, double const factor, __m128d const w,
                                 __m128d const last)
    requires(has_factor)
{
    _mm_storeu_pd(node, _mm_fmadd_pd(_mm_mul_pd(w, last), _mm_set1_pd(factor), _mm_loadu_pd(node)));
}
template<bool has_factor>
DAMN_ALWAYS_INLINE void pair_add(double* const node, double const, __m128d const w,
                                 __m128d const last)
    requires(not has_factor)
{
    _mm_storeu_pd(node, _mm_fmadd_pd(w, last, _mm_loadu_pd(node)));
}
template<typename Entries, std::size_t... K, std::size_t... J, typename... T>
DAMN_ALWAYS_INLINE void pair_write(std::index_sequence<K...>, std::index_sequence<J...>,
                                   auto const& factors, std::size_t const at, double const w,
                                   std::array<double, 2> const& last, T* __restrict... nodes)
{
    auto const w2    = _mm_set1_pd(w);
    auto const last2 = _mm_loadu_pd(last.data());
    (pair_add<std::tuple_element_t<K, Entries>::has_factor>(nodes + at, factors[J], w2, last2),
     ...);
}

template<typename Sink, typename Entries, typename K, typename J, typename... T>
DAMN_ALWAYS_INLINE void line_of(K const k, J const j, auto const& f, std::size_t const at,
                                double const base, std::array<double, 2> const& weights,
                                T* __restrict... nodes)
    requires(pair_fma
             and std::is_same_v<Sink, FieldSink<false>> and (std::is_same_v<T, double> and ...))
{
    pair_write<Entries>(k, j, f, at, base, weights, nodes...);
}
#endif

constexpr bool same_shape(auto const& a, auto const& b) DAMN_ALL
{
    for (std::size_t d = 0; d < a.size(); ++d)
        if (a[d] != b[d])
            return false;
    return true;
}

template<std::size_t n>
constexpr bool distinct(std::array<void const*, n> const& data) DAMN_ALL
{
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i + 1; j < n; ++j)
            if (data[i] == data[j])
                return false;
    return true;
}

template<typename Sink, typename Spec_t, std::size_t i, std::size_t... m>
DAMN_ALWAYS_INLINE void group(std::index_sequence<m...>, auto const& entries, auto const& stencil,
                              auto const& particle, double const coef, auto& fields) DAMN_ALL
{
    constexpr auto members = Spec_t::template members<i>();
    auto constexpr c       = Spec_t::template Entry<i>::centering;
    auto constexpr k       = std::index_sequence<members.first[m]...>{};
    auto& lead             = std::get<i>(fields);
    auto const offset      = corner<c>(lead, stencil);
    assert((same_shape(std::get<members.first[m]>(fields).shape(), lead.shape()) and ...));
    assert(distinct(std::array<void const*, sizeof...(m)>{
        static_cast<void const*>(std::get<members.first[m]>(fields).data())...}));
    nodes_of<Sink, typename Spec_t::Entries_t, c>(
        k, std::make_index_sequence<sizeof...(m)>{}, factors(k, entries, particle), stencil,
        std::get<i>(entries).scale(particle, coef), strides<c>(lead.shape()),
        (std::get<members.first[m]>(fields).data() + offset)...);
}

template<typename Sink, typename Spec_t, std::size_t i>
DAMN_ALWAYS_INLINE void lead(auto const& entries, auto const& stencil, auto const& particle,
                             double const coef, auto& fields)
    requires(Spec_t::template leads<i>())
DAMN_ALL
{
    group<Sink, Spec_t, i>(std::make_index_sequence<Spec_t::template members<i>().second>{},
                           entries, stencil, particle, coef, fields);
}
template<typename Sink, typename Spec_t, std::size_t i>
DAMN_ALWAYS_INLINE void lead(auto const&, auto const&, auto const&, double const, auto&)
    requires(not Spec_t::template leads<i>())
DAMN_ALL
{
}

template<typename Sink, typename Spec_t, std::size_t... i>
DAMN_ALWAYS_INLINE void scatter(std::index_sequence<i...>, auto const& entries, auto const& stencil,
                                auto const& particle, double const coef, auto& fields) DAMN_ALL
{
    (lead<Sink, Spec_t, i>(entries, stencil, particle, coef, fields), ...);
}

} // namespace plamn::core::mesh::detail

#endif // PLAMN_CORE_NUMERICS_MESH_SCATTER_HPP
