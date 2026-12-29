#ifndef PLAMN_CORE_MODELS_QUANTITIES_QUANTITY_HPP
#define PLAMN_CORE_MODELS_QUANTITIES_QUANTITY_HPP

// what a quantity is (Phys, Comp: the same in every model) and where it lives (centering:
// per model, since models discretise the same physics differently)

#include "plamn/core/def.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/centering.hpp"

#include <cstddef>
#include <cstdint>

namespace plamn::core
{
using damn::core::Centering;

enum class Phys : std::uint8_t {
    B,
    E,
    J,
    Rho,
    V,
    P,
    M, // momentum tensor
    Etot,
    RhoV,
    ScalarFlux, // comp = face direction
    VecFlux,    // comp = (component, face direction)
    AllPrimal,  // scratch, any quantity on primal nodes
    AllDual,    // scratch, any quantity at cell centres
};

// tensor components: (row, column); for VecFlux (vector component, face direction)
enum class Comp : std::uint8_t { scalar, x, y, z, xx, xy, xz, yx, yy, yz, zx, zy, zz };

struct Quantity
{
    Phys phys;
    Comp comp = Comp::scalar;
    damn::core::Centerings<3> centering{};
};

MKN_KUL_FN_SIG_RET constexpr bool same_physics(Quantity const& a, Quantity const& b) DAMN_ALL
{
    return a.phys == b.phys and a.comp == b.comp;
}

template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto centering(Quantity const& q) DAMN_ALL
{
    damn::core::Centerings<dim> c;
    for (std::size_t i = 0; i < dim; ++i)
        c[i] = q.centering[i];
    return c;
}

// a model's scalar quantity: its table's entry (quantity(qty))
template<std::size_t dim, typename Scalar>
    requires requires(Scalar s) { quantity(s); }
MKN_KUL_FN_SIG_RET constexpr damn::core::Centerings<dim> centering(Scalar const qty) DAMN_ALL
{
    return centering<dim>(quantity(qty));
}
} // namespace plamn::core


#endif // PLAMN_CORE_MODELS_QUANTITIES_QUANTITY_HPP
