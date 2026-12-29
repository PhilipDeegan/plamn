#include "plamn/core/def.hpp"
#include "plamn/core/numerics/constrained_transport/hall_electric_field.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/core/data/grid/test_layout_fixtures.hpp"
#include "tst/plamn/core/data/vecfield/test_vecfield_fixtures.hpp"

#include "damn/core/geometry/point.hpp"

#include "mkn/kul/for.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace plamn::core
{
template<std::size_t dim_>
struct HallPatch
{
    auto constexpr static dim = dim_;
    auto constexpr static opts
        = SimOpts{.dimension           = dim,
                  .interp_order        = 1,
                  .reconstruction_type = MHDOpts::ReconstructionType::Linear,
                  .slope_limiter_type  = MHDOpts::SlopeLimiterType::VanLeer,
                  .riemann_solver_type = MHDOpts::RiemannSolverType::Rusanov};
    using Types                   = PLAMN_Types<opts>::MHD;
    using Layout_t                = Types::Layout_t;
    using Grid_t                  = Types::Grid_t;
    auto constexpr static vf_opts = TensorFieldOptions<Types>{};
    using VecField_t              = UsableVecField<vf_opts>;
    using S                       = MHDQuantity::Scalar;
    using V_                      = MHDQuantity::Vector;

    explicit HallPatch(Layout_t const& layout_)
        : layout{layout_}
    {
    }

    Layout_t layout;
    VecField_t J{"J", layout, V_::J}, B{"B", layout, V_::B}, E{"E", layout, V_::E};
    Grid_t rho{"rho", layout, S::rho};

    // f(amr index) on the field's ghost box
    void fill(auto& field, auto&& fn) const
    {
        damn::core::for_each_point(ghost_box(layout, field),
                                   [&](auto const& ijk) { field(ijk) = fn(to_amr(layout, ijk)); });
    }

    template<std::size_t c>
    double hall(auto const& ijk) const
    {
        damn::core::Point<std::size_t, dim> i;
        for (std::size_t d = 0; d < dim; ++d)
            i[d] = static_cast<std::size_t>(ijk[d]);
        return hall_E<c>(J, B, rho, i);
    }
};

template<typename Dim>
struct HallElectricFieldTest : public ::testing::Test
{
};
using Dims_t
    = testing::Types<std::integral_constant<std::size_t, 1>, std::integral_constant<std::size_t, 2>,
                     std::integral_constant<std::size_t, 3>>;
TYPED_TEST_SUITE(HallElectricFieldTest, Dims_t, );

auto static constexpr cells = std::uint32_t{12};

// uniform J, B and rho: every edge's E is (J x B) / rho
TYPED_TEST(HallElectricFieldTest, uniformIsJxBOverRho)
{
    using Patch_t = HallPatch<TypeParam::value>;
    TestLayout<typename Patch_t::Layout_t> const layout{cells};
    Patch_t p{layout};
    std::array<double, 3> const j{.2, .9, -.4}, b{.7, .4, -.6};
    double const rho = 1.6;
    p.fill(p.rho, [&](auto const&) { return rho; });
    for (std::size_t c = 0; c < 3; ++c)
    {
        p.fill(p.J[c], [&](auto const&) { return j[c]; });
        p.fill(p.B[c], [&](auto const&) { return b[c]; });
    }
    std::array<double, 3> const JxB{j[1] * b[2] - j[2] * b[1], j[2] * b[0] - j[0] * b[2],
                                    j[0] * b[1] - j[1] * b[0]};
    mkn::kul::for_N<3>([&](auto c) {
        damn::core::for_each_point(domain_box(p.layout, p.E[c]), [&](auto const& ijk) {
            EXPECT_NEAR(p.template hall<c>(ijk), JxB[c] / rho, 1e-15) << "E[" << c() << "]";
        });
    });
}

// the Hall field does no work: J nonzero away from the box's edges only (no boundary terms),
//  B and rho varying, the sum over every edge of J.E_hall is 0 up to round off
TYPED_TEST(HallElectricFieldTest, doesNoWork)
{
    using Patch_t = HallPatch<TypeParam::value>;
    TestLayout<typename Patch_t::Layout_t> const layout{cells};
    Patch_t p{layout};
    auto const wave = [](auto const& amr, double const base, double const k) {
        double v = base;
        for (std::size_t d = 0; d < amr.size(); ++d)
            v += .3 * std::sin(k * (amr[d] + 1) * (d + 1));
        return v;
    };
    auto const inside = [](auto const& amr) {
        for (std::size_t d = 0; d < amr.size(); ++d)
            if (amr[d] < 3 or amr[d] >= static_cast<int>(cells) - 3)
                return false;
        return true;
    };
    p.fill(p.rho, [&](auto const& amr) { return wave(amr, 1.5, .7); });
    for (std::size_t c = 0; c < 3; ++c)
    {
        p.fill(p.B[c], [&](auto const& amr) { return wave(amr, .5 - .3 * c, 1.1 + c); });
        p.fill(p.J[c], [&](auto const& amr) {
            return inside(amr) ? wave(amr, .2 * c - .1, .9 + .4 * c) : 0.;
        });
    }

    double work = 0, scale = 0;
    mkn::kul::for_N<3>([&](auto c) {
        damn::core::for_each_point(domain_box(p.layout, p.E[c]), [&](auto const& ijk) {
            auto const jE = p.J[c](ijk) * p.template hall<c>(ijk);
            work += jE;
            scale += std::abs(jE);
        });
    });
    EXPECT_GT(scale, .1);
    EXPECT_NEAR(work, 0., 1e-14 * scale);
}

} // namespace plamn::core

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
