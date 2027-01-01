// Ohm's electron pressure term: the isothermal closure's, -Te grad(ln n), has no discrete curl, so
//  noisy densities make no magnetic field; -grad(Pe) / (n on the edge) does

#include "plamn/core/data/grid/layout_defs.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/numerics/faraday/faraday_transformer.hpp"
#include "plamn/core/numerics/ohm/ohm.hpp"
#include "plamn/core/numerics/ohm/ohm_transformer.hpp"
#include "plamn/plamn_core.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/core/data/vecfield/test_vecfield_fixtures.hpp"

#include "damn/core/data/grid/grid.hpp"
#include "damn/core/data/ndarray/ndarray_vector.hpp"
#include "damn/core/geometry/box.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <random>

using namespace plamn::core;

namespace
{
template<std::size_t dim>
struct PressureCase
{
    using Hybrid_t                   = PLAMN_Types<plamn::SimOpts{dim, 1}>::Hybrid;
    using Layout_t                   = Hybrid_t::Layout_t;
    auto static constexpr field_opts = TensorFieldOptions<Hybrid_t>{};
    using VecField_t                 = UsableVecField<field_opts>;
    using Grid_t = damn::core::Grid<damn::core::NdArrayVector<dim>, HybridQuantity::Scalar>;

    static constexpr double Te = 0.7;

    static auto layout()
    {
        using Box_t = damn::core::Box<int, dim>;
        if constexpr (dim == 2)
            return Layout_t{Box_t{{0, 0}, {19, 11}}, {0.1, 0.2}, {}};
        else
            return Layout_t{Box_t{{0, 0, 0}, {11, 9, 7}}, {0.1, 0.2, 0.3}, {}};
    }

    Layout_t const L = layout();
    Grid_t n{"n", HybridQuantity::Scalar::rho, alloc_shape(L, HybridQuantity::Scalar::rho)};
    Grid_t P{"P", HybridQuantity::Scalar::P, alloc_shape(L, HybridQuantity::Scalar::P)};
    VecField_t V{"V", L, HybridQuantity::Vector::V}, B{"B", L, HybridQuantity::Vector::B},
        J{"J", L, HybridQuantity::Vector::J}, E{"E", L, HybridQuantity::Vector::E},
        Bnew{"Bnew", L, HybridQuantity::Vector::B};

    // n on every node, P = Te n; V, B, J zero: E is the pressure term alone
    explicit PressureCase(auto&& density)
    {
        for (std::size_t i = 0; i < n.size(); ++i)
        {
            n.data()[i] = density(i);
            P.data()[i] = Te * n.data()[i];
        }
        for (auto* f : {&V, &B, &J, &E, &Bnew})
            for (std::size_t c = 0; c < 3; ++c)
                std::fill_n((*f)[c].data(), (*f)[c].size(), 0.);
    }

    void ohm(std::optional<double> const isothermal_Te)
    {
        OhmTransformer{OhmInfo{0., 0.}, isothermal_Te}(L, n, V, P, B, J, E);
    }

    static double max_abs(VecField_t const& v)
    {
        double m = 0;
        for (std::size_t c = 0; c < 3; ++c)
            for (std::size_t i = 0; i < v[c].size(); ++i)
                m = std::max(m, std::abs(v[c].data()[i]));
        return m;
    }

    // the largest |curl E| over the largest |E| / dx: Faraday's change of B in a unit time
    double relative_curl()
    {
        FaradayTransformer{1.}(L, B, E, Bnew, 1.);
        return max_abs(Bnew) / (max_abs(E) / std::ranges::min(L.dx));
    }

    // a density with particle noise: 20% around 1
    static PressureCase noisy()
    {
        std::mt19937 gen{1337};
        std::uniform_real_distribution<double> noise{0.8, 1.2};
        return PressureCase{[&](std::size_t) { return noise(gen); }};
    }
};

template<std::size_t dim>
void isothermal_term_has_no_curl()
{
    auto c = PressureCase<dim>::noisy();
    c.ohm(PressureCase<dim>::Te);
    EXPECT_GT(PressureCase<dim>::max_abs(c.E), 0.);
    EXPECT_LT(c.relative_curl(), 1e-13);
}

template<std::size_t dim>
void gradient_over_mean_density_has_a_curl()
{
    auto c = PressureCase<dim>::noisy();
    c.ohm(std::nullopt);
    EXPECT_GT(c.relative_curl(), 1e-4);
}

// a smooth density: the two forms agree to second order in the nodes' relative difference
template<std::size_t dim>
void forms_agree_on_a_smooth_density()
{
    auto const smooth = [](std::size_t i) { return 1. + 0.1 * std::sin(0.0005 * i); };
    PressureCase<dim> isothermal{smooth}, general{smooth};
    isothermal.ohm(PressureCase<dim>::Te);
    general.ohm(std::nullopt);
    double diff = 0;
    for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t i = 0; i < isothermal.E[c].size(); ++i)
            diff = std::max(diff, std::abs(isothermal.E[c].data()[i] - general.E[c].data()[i]));
    auto const scale = PressureCase<dim>::max_abs(general.E);
    EXPECT_GT(scale, 0.);
    EXPECT_LT(diff, 1e-4 * scale);
}
} // namespace

TEST(OhmPressure, isothermalTermHasNoCurl2D)
{
    isothermal_term_has_no_curl<2>();
}
TEST(OhmPressure, isothermalTermHasNoCurl3D)
{
    isothermal_term_has_no_curl<3>();
}
TEST(OhmPressure, gradientOverMeanDensityHasACurl2D)
{
    gradient_over_mean_density_has_a_curl<2>();
}
TEST(OhmPressure, gradientOverMeanDensityHasACurl3D)
{
    gradient_over_mean_density_has_a_curl<3>();
}
TEST(OhmPressure, formsAgreeOnASmoothDensity2D)
{
    forms_agree_on_a_smooth_density<2>();
}
TEST(OhmPressure, formsAgreeOnASmoothDensity3D)
{
    forms_agree_on_a_smooth_density<3>();
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
