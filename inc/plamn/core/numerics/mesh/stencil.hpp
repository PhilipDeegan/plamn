#ifndef PLAMN_CORE_NUMERICS_MESH_STENCIL_HPP
#define PLAMN_CORE_NUMERICS_MESH_STENCIL_HPP

// a particle's stencil: per direction the start index and the order + 1 weights of the nodes it
//  reaches, for primal and for dual nodes, and the primal weights averaged to the dual nodes
//  (order + 2 of them): doc/core/numerics/mesh_ops.md

#include "plamn/core/models/quantities/quantity.hpp"

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/math/fixed_fma.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace plamn::core::mesh
{
// how a gather weighs a direction: by the nodes' centering, or (averaged, dual nodes) by the
//  primal weights averaged to them, dual node j by (S_j + S_j+1) / 2
//  (doc/core/numerics/ohm_energy.md)
enum class Weighing : std::uint8_t { primal = 0, dual = 1, averaged = 2 };

// c: Weighing::averaged
template<auto c>
inline constexpr bool is_averaged = false;
template<>
inline constexpr bool is_averaged<Weighing::averaged> = true;

// a centering's directions as a gather weighs them, the dual ones averaged
template<std::size_t dim>
constexpr std::array<Weighing, dim> averaged_on_dual(std::array<Centering, dim> const& c);

template<std::size_t dim_, std::size_t order_>
struct Stencil
{
    auto static constexpr dim   = dim_;
    auto static constexpr order = order_;
    auto static constexpr size  = order + 1; // nodes per direction

    using Starts            = std::array<std::uint16_t, dim>;
    using Weights_t         = std::array<std::array<double, size>, dim>;
    using AveragedWeights_t = std::array<std::array<double, size + 1>, dim>;

    // the nodes of centering for a particle in cell iCell (local: to_local(amr cell)) at delta
    template<Centering centering>
    void set(auto const& iCell, auto const& delta) DAMN_ALL;
    // the averaged weights from the primal ones (set first)
    void set_averaged() DAMN_ALL;

    // c: a Centering or a Weighing
    template<auto c>
    MKN_KUL_FN_SIG_RET auto const& start(std::size_t const d) const DAMN_ALL;
    template<auto c>
    MKN_KUL_FN_SIG_RET auto const& weight(std::size_t const d) const DAMN_ALL;

    // the start indices and weights of centering, index[Centering]
    std::array<Starts, 2> starts;
    std::array<Weights_t, 2> weights;
    // the dual nodes' averaged weights (Weighing::averaged): from the primal start - 1
    Starts averaged_starts;
    AveragedWeights_t averaged_weights;
};

// what to set: the centerings a spec reads or writes, and the averaged weights (with the primal)
struct Centerings
{
    bool primal = false, dual = false, averaged = false;
};

// the stencil of a particle for the centerings asked, its cell local through to_local (a layout's,
//  or minus a box's lower corner)
template<Centerings which>
void set(auto& stencil, auto const& to_local, auto const& particle) DAMN_ALL;

// the weights of the order + 1 nodes at pos from the first: every product summed through mul_add,
//  else each inlined copy of set may fuse differently (damn/core/math/fixed_fma.hpp) and two
//  deposits of one particle get weights an ulp apart
template<std::size_t order>
struct Weights;

// the nodes left of the particle's cell the stencil starts at, per order and centering
template<std::size_t order, Centering c>
constexpr int start_left_shift(double const delta)
    requires(order == 1 and c == Centering::primal)
DAMN_ALL;
template<std::size_t order, Centering c>
constexpr int start_left_shift(double const delta)
    requires(order == 1 and c == Centering::dual)
DAMN_ALL;
template<std::size_t order, Centering c>
constexpr int start_left_shift(double const delta)
    requires(order == 2 and c == Centering::primal)
DAMN_ALL;
template<std::size_t order, Centering c>
constexpr int start_left_shift(double const delta)
    requires(order == 2 and c == Centering::dual)
DAMN_ALL;
template<std::size_t order, Centering c>
constexpr int start_left_shift(double const delta)
    requires(order == 3 and c == Centering::primal)
DAMN_ALL;
template<std::size_t order, Centering c>
constexpr int start_left_shift(double const delta)
    requires(order == 3 and c == Centering::dual)
DAMN_ALL;

} // namespace plamn::core::mesh

namespace plamn::core::mesh::detail
{
template<bool wanted, Centering c>
void set_if(auto& stencil, auto const& iCell, auto const& delta)
    requires(wanted)
DAMN_ALL;
template<bool wanted, Centering c>
void set_if(auto& stencil, auto const& iCell, auto const& delta)
    requires(not wanted)
DAMN_ALL;
} // namespace plamn::core::mesh::detail


namespace plamn::core::mesh
{
template<std::size_t dim, std::size_t order>
template<Centering centering>
DAMN_ALWAYS_INLINE void Stencil<dim, order>::set(auto const& iCell, auto const& delta) DAMN_ALL
{
    // dual nodes sit half a cell right of primal ones
    auto constexpr offset = centering == Centering::dual ? .5 : 0.;
    auto constexpr c      = static_cast<std::size_t>(centering);
    for (std::size_t d = 0; d < dim; ++d)
    {
        auto const shift = start_left_shift<order, centering>(delta[d]);
        auto const start = iCell[d] - shift;
        // a start is a patch local node index: a patch of 65535 cells in a direction would overflow
        assert(start >= 0 and start <= std::numeric_limits<typename Starts::value_type>::max());
        starts[c][d] = static_cast<typename Starts::value_type>(start);
        // from delta alone: (iCell + delta) - start would round at the magnitude of the local
        //  index, the weights of a particle would depend on where its patch starts
        Weights<order>::compute(delta[d] + (shift - offset), weights[c][d]);
    }
}

template<std::size_t dim, std::size_t order>
DAMN_ALWAYS_INLINE void Stencil<dim, order>::set_averaged() DAMN_ALL
{
    auto constexpr p = static_cast<std::size_t>(Centering::primal);
    for (std::size_t d = 0; d < dim; ++d)
    {
        // the dual node left of the first primal one: inside the ghost box (stencilReach)
        assert(starts[p][d] > 0);
        averaged_starts[d] = static_cast<typename Starts::value_type>(starts[p][d] - 1);
        auto const& w      = weights[p][d];
        auto& a            = averaged_weights[d];
        a[0]               = .5 * w[0];
        for (std::size_t i = 1; i < size; ++i)
            a[i] = .5 * (w[i - 1] + w[i]);
        a[size] = .5 * w[size - 1];
    }
}

template<std::size_t dim, std::size_t order>
template<auto c>
DAMN_ALWAYS_INLINE auto const& Stencil<dim, order>::start(std::size_t const d) const DAMN_ALL
{
    if constexpr (is_averaged<c>)
        return averaged_starts[d];
    else
        return starts[static_cast<std::size_t>(c)][d];
}
template<std::size_t dim, std::size_t order>
template<auto c>
DAMN_ALWAYS_INLINE auto const& Stencil<dim, order>::weight(std::size_t const d) const DAMN_ALL
{
    if constexpr (is_averaged<c>)
        return averaged_weights[d];
    else
        return weights[static_cast<std::size_t>(c)][d];
}

template<std::size_t dim>
constexpr std::array<Weighing, dim> averaged_on_dual(std::array<Centering, dim> const& c)
{
    std::array<Weighing, dim> out{};
    for (std::size_t d = 0; d < dim; ++d)
        out[d] = c[d] == Centering::dual ? Weighing::averaged : Weighing::primal;
    return out;
}

template<Centerings which>
DAMN_ALWAYS_INLINE void set(auto& stencil, auto const& to_local, auto const& particle) DAMN_ALL
{
    auto const iCell  = to_local(damn::core::Point{particle.iCell()});
    auto const& delta = particle.delta();
    detail::set_if<which.dual, Centering::dual>(stencil, iCell, delta);
    detail::set_if<which.primal or which.averaged, Centering::primal>(stencil, iCell, delta);
    if constexpr (which.averaged)
        stencil.set_averaged();
}

template<>
struct Weights<1>
{
    DAMN_ALWAYS_INLINE static void compute(double const pos, std::array<double, 2>& w) DAMN_ALL
    {
        w[1] = pos;
        w[0] = 1. - w[1];
    }
};

template<>
struct Weights<2>
{
    DAMN_ALWAYS_INLINE static void compute(double const pos, std::array<double, 3>& w) DAMN_ALL
    {
        auto const delta = 1. - pos;
        auto const coef1 = 0.5 + delta;
        auto const coef3 = 0.5 - delta;
        w[0]             = 0.5 * coef1 * coef1;
        w[1]             = damn::core::mul_add(-delta, delta, 0.75);
        w[2]             = 0.5 * coef3 * coef3;
    }
};

template<>
struct Weights<3>
{
    DAMN_ALWAYS_INLINE static void compute(double const pos, std::array<double, 4>& w) DAMN_ALL
    {
        constexpr double _4_over_3 = 4. / 3.;
        constexpr double _2_over_3 = 2. / 3.;

        auto const index = 0. - pos; // as start index 0 - pos: not -pos (the sign of a zero)
        auto const coef1 = damn::core::mul_add(0.5, index, 1.);
        auto const coef2 = index + 1;
        auto const coef3 = index + 2;
        auto const coef4 = damn::core::mul_add(-0.5, index + 3, 1.);

        w[0] = _4_over_3 * coef1 * coef1 * coef1;
        w[1] = damn::core::mul_add(-0.5, coef2 * coef2 * coef2,
                                   damn::core::mul_add(-coef2, coef2, _2_over_3));
        w[2] = damn::core::mul_add(0.5, coef3 * coef3 * coef3,
                                   damn::core::mul_add(-coef3, coef3, _2_over_3));
        w[3] = _4_over_3 * coef4 * coef4 * coef4;
    }
};

template<std::size_t order, Centering c>
constexpr int start_left_shift(double const)
    requires(order == 1 and c == Centering::primal)
DAMN_ALL
{
    return 0;
}
template<std::size_t order, Centering c>
constexpr int start_left_shift(double const delta)
    requires(order == 1 and c == Centering::dual)
DAMN_ALL
{
    return delta < .5 ? 1 : 0;
}
template<std::size_t order, Centering c>
constexpr int start_left_shift(double const delta)
    requires(order == 2 and c == Centering::primal)
DAMN_ALL
{
    return delta < .5 ? 1 : 0;
}
template<std::size_t order, Centering c>
constexpr int start_left_shift(double const)
    requires(order == 2 and c == Centering::dual)
DAMN_ALL
{
    return 1;
}
template<std::size_t order, Centering c>
constexpr int start_left_shift(double const)
    requires(order == 3 and c == Centering::primal)
DAMN_ALL
{
    return 1;
}
template<std::size_t order, Centering c>
constexpr int start_left_shift(double const delta)
    requires(order == 3 and c == Centering::dual)
DAMN_ALL
{
    return delta < .5 ? 2 : 1;
}

} // namespace plamn::core::mesh


namespace plamn::core::mesh::detail
{
template<bool wanted, Centering c>
DAMN_ALWAYS_INLINE void set_if(auto& stencil, auto const& iCell, auto const& delta)
    requires(wanted)
DAMN_ALL
{
    stencil.template set<c>(iCell, delta);
}
template<bool wanted, Centering c>
DAMN_ALWAYS_INLINE void set_if(auto&, auto const&, auto const&)
    requires(not wanted)
DAMN_ALL
{
}
} // namespace plamn::core::mesh::detail

#endif // PLAMN_CORE_NUMERICS_MESH_STENCIL_HPP
