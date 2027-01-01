#ifndef PLAMN_OHM_HPP
#define PLAMN_OHM_HPP

#include "plamn/core/data/grid/layout_defs.hpp"
#include "plamn/core/numerics/differential_operators.hpp"

#include "plamn/input/ohm.hpp"

#include "damn/core/data/grid/component.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/point.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace plamn::core
{
struct OhmInfo
{
    using HyperMode = input::Ohm::HyperMode;

    double const eta;
    double const nu;
    HyperMode const hyper_mode = HyperMode::spatial;

    bool isResistive() const { return eta > 0.0; }
    bool isHyperResistive() const { return nu > 0.0; }

    // checked: the resistivities finite and >= 0, hyper_mode one of the modes
    OhmInfo static FROM(input::Ohm const& ohm)
    {
        auto const resistivity = [](double const v) { return std::isfinite(v) and v >= 0; };
        if (!resistivity(ohm.resistivity) or !resistivity(ohm.hyper_resistivity))
            throw std::runtime_error("plamn ohm: resistivity and hyper_resistivity finite, >= 0");
        if (ohm.hyper_mode >= HyperMode::count)
            throw std::runtime_error("plamn ohm: hyper_mode constant or spatial");
        return {ohm.resistivity, ohm.hyper_resistivity, ohm.hyper_mode};
    }
};

template<typename Layout>
class Ohm : public OhmInfo
{
    using Super                     = OhmInfo;
    constexpr static auto dimension = Layout::dimension;
    using Scalar                    = std::decay_t<decltype(Layout::options)>::FieldOptions::Scalar;

public:
    // Te: the isothermal closure's electron temperature, read when isothermal (below)
    explicit Ohm(OhmInfo const& info, Layout const& layout, double const Te = 0)
        : Super{info}
        , layout_{layout}
        , Te_{Te}
    {
    }

    // E component c at one point: gradPe_c is that component of grad(layout, Pe), layout the
    //  one of the fields at ijk (patch or tile). The resistive / hyper-resistive runtime flags,
    //  the hyper mode and the pressure term's form come in as compile-time tags: no branch on
    //  them per point (the loops vectorise), the projection / laplacian are skipped when eta or
    //  nu is zero. isothermal: the pressure term -Te grad(ln n), Pe unread
    //  n: the ion charge density, F: the total ion charge flux sum_s q_s F_s (moment nodes)
    template<auto c, bool isResistive, bool isHyperResistive, HyperMode hyper, bool isothermal>
    void operator()(auto const& ijk, auto const& n, auto const& F, auto const& gradPe_c,
                    auto const& B, auto const& J, auto& E) const DAMN_ALL
    {
        static_assert(damn::core::Components::check<c>());

        auto E_ = ideal_<c>(n, F, B, J, ijk);
        if constexpr (isothermal)
            E_ += isothermal_pressure_<c>(n, ijk);
        else
            E_ += pressure_<c>(n, gradPe_c, ijk);

        if constexpr (isResistive)
            E_ += resistive_<c>(J, ijk);
        if constexpr (isHyperResistive)
            E_ += hyperresistive_<c, hyper>(J, B, n, ijk);

        E(c)(ijk) = E_;
    }

private:
    Layout layout_; // GPU copy needs object not pointer!
    double Te_;

    // The ideal term -Ve x B = -G x B / n, G = F - J the electron flux on the E nodes, w = B / n
    //  on the B nodes, each product averaged to the B node and back:
    //   E_x = -P_{Bz->Ex}(wz P_{Ey->Bz} Gy) + P_{By->Ex}(wy P_{Ez->By} Gz), cyclic
    //  so that it does no work on the electrons (doc/core/numerics/ohm_energy.md). Reads n and F
    //  one node beyond the box E is computed on, J one edge beyond.
    template<auto component, typename VecField>
    auto ideal_(auto const& n, VecField const& F, VecField const& B, VecField const& J,
                damn::core::Point<std::size_t, dimension> const index) const DAMN_ALL
    {
        using Point_t = damn::core::Point<std::size_t, dimension>;

        // G component c on its E node
        auto const G = [&]<auto c, auto Fq, auto Eq>() {
            return [&](Point_t const& ijk) { return project<Fq, Eq>(F(c), ijk) - J(c)(ijk); };
        };
        auto const Gx = G.template operator()<damn::core::Component::X, Scalar::Vx, Scalar::Ex>();
        auto const Gy = G.template operator()<damn::core::Component::Y, Scalar::Vy, Scalar::Ey>();
        auto const Gz = G.template operator()<damn::core::Component::Z, Scalar::Vz, Scalar::Ez>();

        // B_c / n on the B_c node times the G component Gq (on Eq nodes) averaged to it
        auto const wG = [&]<auto c, auto Bq, auto Eq>(auto const& Gq) {
            return [&, Gq](Point_t const& ijk) {
                return B(c)(ijk) / project<Scalar::rho, Bq>(n, ijk) * project<Eq, Bq>(Gq, ijk);
            };
        };

        if constexpr (component == damn::core::Component::X)
            return -project<Scalar::Bz, Scalar::Ex>(
                       wG.template operator()<damn::core::Component::Z, Scalar::Bz, Scalar::Ey>(Gy),
                       index)
                   + project<Scalar::By, Scalar::Ex>(
                       wG.template operator()<damn::core::Component::Y, Scalar::By, Scalar::Ez>(Gz),
                       index);

        if constexpr (component == damn::core::Component::Y)
            return project<Scalar::Bz, Scalar::Ey>(
                       wG.template operator()<damn::core::Component::Z, Scalar::Bz, Scalar::Ex>(Gx),
                       index)
                   - project<Scalar::Bx, Scalar::Ey>(
                       wG.template operator()<damn::core::Component::X, Scalar::Bx, Scalar::Ez>(Gz),
                       index);

        if constexpr (component == damn::core::Component::Z)
            return -project<Scalar::By, Scalar::Ez>(
                       wG.template operator()<damn::core::Component::Y, Scalar::By, Scalar::Ex>(Gx),
                       index)
                   + project<Scalar::Bx, Scalar::Ez>(
                       wG.template operator()<damn::core::Component::X, Scalar::Bx, Scalar::Ey>(Gy),
                       index);
    }


    template<auto component, typename Field>
    auto pressure_(Field const& n, auto const& gradPe,
                   damn::core::Point<std::size_t, Field::dimension> index) const DAMN_ALL
    {
        if constexpr (component == damn::core::Component::X)
        {
            auto const nOnEx = project<Scalar::rho, Scalar::Ex>(n, index);

            return -gradPe(index) / nOnEx;
        }

        else if constexpr (component == damn::core::Component::Y)
        {
            if constexpr (dimension >= 2)
            {
                auto const nOnEy = project<Scalar::rho, Scalar::Ey>(n, index);

                return -gradPe(index) / nOnEy;
            }
            else
            {
                return 0.;
            }
        }

        else if constexpr (component == damn::core::Component::Z)
        {
            if constexpr (dimension >= 3)
            {
                auto const nOnEz = project<Scalar::rho, Scalar::Ez>(n, index);

                return -gradPe(index) / nOnEz;
            }
            else
            {
                return 0.;
            }
        }
    }




    // Pe = Te n, Te uniform: -grad(Pe) / n = -Te grad(ln n), the difference of ln n between the
    //  edge's two nodes. A gradient of a node value: its discrete curl vanishes, so density noise
    //  makes no magnetic field, which -grad(Pe) / (n on the edge) does. n > 0 on the nodes read
    template<auto component, typename Field>
    auto isothermal_pressure_(Field const& n,
                              damn::core::Point<std::size_t, Field::dimension> index) const DAMN_ALL
    {
        constexpr auto d = detail::vector_component_index<component>();
        if constexpr (d < dimension)
            return -Te_ / layout_.dx[d]
                   * (std::log(detail::shifted<d>(n, index, 1))
                      - std::log(detail::shifted<d>(n, index, 0)));
        else
            return 0.;
    }


    template<auto component>
    auto resistive_(auto const& J, damn::core::Point<std::size_t, dimension> index) const DAMN_ALL
    {
        auto const& Jxyx = J(component);

        if constexpr (component == damn::core::Component::X)
        {
            auto const jxOnEx = project<Scalar::Jx, Scalar::Ex>(Jxyx, index);
            return eta * jxOnEx;
        }

        if constexpr (component == damn::core::Component::Y)
        {
            auto const jyOnEy = project<Scalar::Jy, Scalar::Ey>(Jxyx, index);
            return eta * jyOnEy;
        }

        if constexpr (component == damn::core::Component::Z)
        {
            auto const jzOnEz = project<Scalar::Jz, Scalar::Ez>(Jxyx, index);
            return eta * jzOnEz;
        }
    }

    // one overload per HyperMode (a new mode: a compile error here, add its overload)
    static_assert(static_cast<std::underlying_type_t<HyperMode>>(HyperMode::count) == 2);

    template<auto component, HyperMode hyper, typename VecField>
        requires(hyper == HyperMode::constant)
    auto hyperresistive_(VecField const& J, VecField const&, auto const&,
                         damn::core::Point<std::size_t, VecField::dimension> index) const DAMN_ALL
    {
        return constant_hyperresistive_<component>(J, index);
    }

    template<auto component, HyperMode hyper, typename VecField>
        requires(hyper == HyperMode::spatial)
    auto hyperresistive_(VecField const& J, VecField const& B, auto const& n,
                         damn::core::Point<std::size_t, VecField::dimension> index) const DAMN_ALL
    {
        return spatial_hyperresistive_<component>(J, B, n, index);
    }


    template<auto component, typename VecField>
    auto constant_hyperresistive_(
        VecField const& J, damn::core::Point<std::size_t, VecField::dimension> index) const DAMN_ALL
    {
        return -nu * laplacian(layout_, J(component), index);
    }

    template<auto component, typename VecField>
    auto spatial_hyperresistive_(
        VecField const& J, VecField const& B, auto const& n,
        damn::core::Point<std::size_t, VecField::dimension> index) const DAMN_ALL
    {
        // 1 / 4^level, exact (no pow call per point: it blocks vectorisation)
        auto const lvlCoeff = 1. / static_cast<double>(std::uint64_t{1} << (2 * layout_.level));

        auto constexpr min_density = 0.1;
        auto computeHR             = [&]<auto dst>() {
            auto const BxOnE = project<Scalar::Bx, dst>(B(damn::core::Component::X), index);
            auto const ByOnE = project<Scalar::By, dst>(B(damn::core::Component::Y), index);
            auto const BzOnE = project<Scalar::Bz, dst>(B(damn::core::Component::Z), index);
            auto const nOnE  = project<Scalar::rho, dst>(n, index);
            auto b           = std::sqrt(BxOnE * BxOnE + ByOnE * ByOnE + BzOnE * BzOnE);

            return -nu * (b / (nOnE + min_density) + 1) * lvlCoeff
                   * laplacian(layout_, J(component), index);
        };
        if constexpr (component == damn::core::Component::X)
        {
            return computeHR.template operator()<Scalar::Ex>();
        }
        if constexpr (component == damn::core::Component::Y)
        {
            return computeHR.template operator()<Scalar::Ey>();
        }
        if constexpr (component == damn::core::Component::Z)
        {
            return computeHR.template operator()<Scalar::Ez>();
        }
    }
};

} // namespace plamn::core

#endif
