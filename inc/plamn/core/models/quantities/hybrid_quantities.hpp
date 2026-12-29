#ifndef PLAMN_CORE_HYBRID_HYBRID_QUANTITIES_HPP
#define PLAMN_CORE_HYBRID_HYBRID_QUANTITIES_HPP

#include "plamn/core/def.hpp"
#include "plamn/core/models/quantities/quantity.hpp"

#include "damn/amr/cartesian/yee.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/centering.hpp"

#include "mkn/kul/enum.hpp"
#include "mkn/kul/throw.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace plamn::core
{
class HybridQuantity
{
public:
    enum class Scalar : std::uint16_t {
        Bx = 0, // magnetic field components
        By,
        Bz,
        Ex, // electric field components
        Ey,
        Ez,
        Jx, // current density components
        Jy,
        Jz,
        rho, // charge density
        Vx,  // bulk velocity components
        Vy,
        Vz,
        P,   // pressure
        Mxx, // momentum tensor components
        Mxy,
        Mxz,
        Myy,
        Myz,
        Mzz,
        AllDual, // scratch at cell centres: an MHD level's primitives refined over it
        count,
        INVALID
    };
    enum class Vector : std::uint16_t { B = 0, E, J, V, count, INVALID };
    enum class Tensor : std::uint16_t { M = 0, count, INVALID };

    static constexpr auto vector_components
        = mkn::kul::make_enum_table<Vector, std::array<Scalar, 3>>({
            {Vector::B, {Scalar::Bx, Scalar::By, Scalar::Bz}},
            {Vector::E, {Scalar::Ex, Scalar::Ey, Scalar::Ez}},
            {Vector::J, {Scalar::Jx, Scalar::Jy, Scalar::Jz}},
            {Vector::V, {Scalar::Vx, Scalar::Vy, Scalar::Vz}},
        });

    static constexpr auto all_primal_field = Scalar::rho;

    template<std::size_t rank>
        requires(rank == 1 or rank == 2)
    using TensorType = std::conditional_t<rank == 1, Vector, Tensor>;


    MKN_KUL_FN_SIG_RET static constexpr auto B() { return componentsQuantities(Vector::B); }
    MKN_KUL_FN_SIG_RET static constexpr auto E() { return componentsQuantities(Vector::E); }
    MKN_KUL_FN_SIG_RET static constexpr auto J() { return componentsQuantities(Vector::J); }
    MKN_KUL_FN_SIG_RET static constexpr auto V() { return componentsQuantities(Vector::V); }

    MKN_KUL_FN_SIG_RET static constexpr std::array<Scalar, 3> componentsQuantities(Vector const qty)
    {
        auto const idx = static_cast<std::size_t>(qty);
        if (idx >= vector_components.size())
            throw std::runtime_error("Error - invalid Vector");
        return vector_components[idx];
    }

    MKN_KUL_FN_SIG_RET static constexpr std::array<Scalar, 6> componentsQuantities(Tensor /*qty*/)
    {
        // no condition, for now there's only the momentum tensor M
        return {{Scalar::Mxx, Scalar::Mxy, Scalar::Mxz, Scalar::Myy, Scalar::Myz, Scalar::Mzz}};
    }
};

auto inline componentsQuantities(HybridQuantity::Vector const qty)
{
    return HybridQuantity::componentsQuantities(qty);
}

auto inline componentsQuantities(HybridQuantity::Tensor const qty)
{
    return HybridQuantity::componentsQuantities(qty);
}

template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto centering(HybridQuantity::Vector const qty)
{
    return damn::core::components_centering<dim>(HybridQuantity::componentsQuantities(qty));
}

template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto centering(HybridQuantity::Tensor const qty)
{
    return damn::core::components_centering<dim>(HybridQuantity::componentsQuantities(qty));
}
} // namespace plamn::core


namespace plamn::core::hybrid
{
namespace yee = damn::amr::cartesian::yee;
using S       = HybridQuantity::Scalar;

// Yee: B on faces, E and J on edges, moments on primal nodes
auto constexpr static quantities = mkn::kul::make_enum_table<S, Quantity>({
    {S::Bx, {Phys::B, Comp::x, yee::face(0)}},
    {S::By, {Phys::B, Comp::y, yee::face(1)}},
    {S::Bz, {Phys::B, Comp::z, yee::face(2)}},
    {S::Ex, {Phys::E, Comp::x, yee::edge(0)}},
    {S::Ey, {Phys::E, Comp::y, yee::edge(1)}},
    {S::Ez, {Phys::E, Comp::z, yee::edge(2)}},
    {S::Jx, {Phys::J, Comp::x, yee::edge(0)}},
    {S::Jy, {Phys::J, Comp::y, yee::edge(1)}},
    {S::Jz, {Phys::J, Comp::z, yee::edge(2)}},
    {S::rho, {Phys::Rho, Comp::scalar, yee::node()}},
    {S::Vx, {Phys::V, Comp::x, yee::node()}},
    {S::Vy, {Phys::V, Comp::y, yee::node()}},
    {S::Vz, {Phys::V, Comp::z, yee::node()}},
    {S::P, {Phys::P, Comp::scalar, yee::node()}},
    {S::Mxx, {Phys::M, Comp::xx, yee::node()}},
    {S::Mxy, {Phys::M, Comp::xy, yee::node()}},
    {S::Mxz, {Phys::M, Comp::xz, yee::node()}},
    {S::Myy, {Phys::M, Comp::yy, yee::node()}},
    {S::Myz, {Phys::M, Comp::yz, yee::node()}},
    {S::Mzz, {Phys::M, Comp::zz, yee::node()}},
    {S::AllDual, {Phys::AllDual, Comp::scalar, yee::cell()}},
});
} // namespace plamn::core::hybrid


namespace plamn::core
{
MKN_KUL_FN_SIG_RET constexpr Quantity quantity(HybridQuantity::Scalar const qty) DAMN_ALL
{
    auto const idx = static_cast<std::size_t>(qty);
    if (idx >= hybrid::quantities.size())
        mkn::kul::throw_runtime_error("Wrong hybridQuantity");
    return hybrid::quantities[idx < hybrid::quantities.size() ? idx : 0];
}
} // namespace plamn::core

#endif
