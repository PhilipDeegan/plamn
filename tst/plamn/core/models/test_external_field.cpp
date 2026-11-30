// B0 = curl A0 from a dipole's or the user's vector potential (core/models/external_field.hpp)

#include "plamn/core/models/external_field.hpp"
#include "plamn/plamn_core.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/core/data/vecfield/test_vecfield_fixtures.hpp"

#include "damn/core/geometry/point.hpp"
#include "damn/core/memory/span.hpp"

#include "mkn/kul/span.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace plamn::core
{
namespace
{
    template<std::size_t dim>
    struct Mesh
    {
        using Hybrid_t                   = PLAMN_Types<SimOpts{dim, 1}>::Hybrid;
        using Layout_t                   = Hybrid_t::Layout_t;
        auto constexpr static field_opts = TensorFieldOptions<Hybrid_t>{};
        using VecField_t                 = UsableVecField<field_opts>;

        // cells per direction from 0, of size dx
        Mesh(double const dx, int const cells)
            : layout{box_(cells), mkn::kul::ConstArray<double, dim>(dx), {}}
        {
        }

        static damn::core::Box<int, dim> box_(int const cells)
        {
            damn::core::Box<int, dim> box;
            for (std::size_t d = 0; d < dim; ++d)
            {
                box.lower[d] = 0;
                box.upper[d] = cells - 1;
            }
            return box;
        }

        // fn(component, x, value) at every node of B's ghost boxes
        void for_each_node(VecField_t const& B, auto&& fn) const
        {
            for (std::size_t c = 0; c < 3; ++c)
            {
                auto const qty       = B[c].physicalQuantity();
                auto const centering = core::centering(layout, qty);
                damn::core::for_each_point(qty_ghost_box(layout, qty), [&](auto const& amr) {
                    fn(c, coordinate(layout.dx, amr, centering), B[c](to_local(layout, amr)));
                });
            }
        }

        Layout_t layout;
        VecField_t b0{"EM_B0", layout, HybridQuantity::Vector::B};
        VecField_t db0dt{"EM_dB0dt", layout, HybridQuantity::Vector::B};
    };

    // a function of space and time from a C++ one, f(x, t) per node
    template<std::size_t dim>
    initializer::SpaceTimeFunction<dim> space_time(auto f)
    {
        return [f](auto const&... args) {
            auto const xyz_t = std::tie(args...);
            std::vector<double> out(std::get<0>(xyz_t).size());
            for (std::size_t i = 0; i < out.size(); ++i)
            {
                std::array<double, dim> x{};
                [&]<std::size_t... d>(std::index_sequence<d...>) {
                    ((x[d] = std::get<d>(xyz_t)[i]), ...);
                }(std::make_index_sequence<dim>{});
                out[i] = f(x, std::get<dim>(xyz_t));
            }
            return mkn::kul::owned_span<double, damn::core::default_span_size_t>(std::move(out));
        };
    }

    template<std::size_t dim>
    initializer::Dict dipole_dict(std::array<double, dim> const& position,
                                  std::array<double, dim> const& moment, double const radius)
    {
        initializer::Dict sim;
        std::array<char const*, 3> constexpr xyz{"x", "y", "z"};
        cppdict::add("external_field/type", static_cast<int>(ExternalFieldType::Dipole), sim);
        for (std::size_t d = 0; d < dim; ++d)
        {
            cppdict::add(std::string{"external_field/position/"} + xyz[d], double{position[d]},
                         sim);
            cppdict::add(std::string{"external_field/moment/"} + xyz[d], double{moment[d]}, sim);
        }
        cppdict::add("external_field/radius", double{radius}, sim);
        return sim;
    }

    // the user's potential: A0 = (0, 0, x y (1 + t)), dA0/dt = (0, 0, x y) when time dependent
    initializer::Dict user_dict(bool const time_dependent)
    {
        initializer::Dict sim;
        auto const zero = [] { return space_time<3>([](auto const&, double) { return 0.; }); };
        cppdict::add("external_field/type", static_cast<int>(ExternalFieldType::UserDefined), sim);
        cppdict::add("external_field/is_time_dependent", bool{time_dependent}, sim);
        cppdict::add("external_field/potential/x", zero(), sim);
        cppdict::add("external_field/potential/y", zero(), sim);
        cppdict::add("external_field/potential/z",
                     space_time<3>([](auto const& x, double t) { return x[0] * x[1] * (1 + t); }),
                     sim);
        if (time_dependent)
        {
            cppdict::add("external_field/potential_time_derivative/x", zero(), sim);
            cppdict::add("external_field/potential_time_derivative/y", zero(), sim);
            cppdict::add("external_field/potential_time_derivative/z",
                         space_time<3>([](auto const& x, double) { return x[0] * x[1]; }), sim);
        }
        return sim;
    }

    // the point dipole's field, outside any radius
    std::array<double, 3> dipole_B(std::array<double, 3> const& r, std::array<double, 3> const& m)
    {
        double const r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        double const rn = std::sqrt(r2);
        double const mr = (m[0] * r[0] + m[1] * r[1] + m[2] * r[2]) / r2;
        std::array<double, 3> B{};
        for (std::size_t c = 0; c < 3; ++c)
            B[c] = (3 * mr * r[c] - m[c]) / (4 * std::numbers::pi * r2 * rn);
        return B;
    }

    // the largest error of B0 to the point dipole's field more than 3 from it, over [0, 8]^3
    double dipole_error(double const dx)
    {
        auto const cells = static_cast<int>(8 / dx);
        Mesh<3> s{dx, cells};
        std::array<double, 3> const p{4.1, 3.9, 4.05}, m{1., -2., 3.};
        ExternalField<3>{dipole_dict<3>(p, m, 0.)}(s.b0, nullptr, s.layout, 0.);
        double err = 0;
        s.for_each_node(s.b0, [&](std::size_t c, auto const& x, double const b) {
            std::array<double, 3> const r{x[0] - p[0], x[1] - p[1], x[2] - p[2]};
            if (std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) > 3)
                err = std::max(err, std::abs(b - dipole_B(r, m)[c]));
        });
        return err;
    }
} // namespace

TEST(ExternalField, dipole_converges_at_second_order)
{
    auto const coarse = dipole_error(.25), fine = dipole_error(.125);
    EXPECT_LT(fine, 1e-2);
    EXPECT_GT(coarse / fine, 3.5);
}

// within the radius A0 = m x r / (4 pi R^3), linear: its discrete curl is 2 m / (4 pi R^3), exact
TEST(ExternalField, dipole_uniform_within_its_radius)
{
    Mesh<3> s{.5, 16};
    std::array<double, 3> const p{4., 4., 4.}, m{0., 1., 50.};
    double const R = 3;
    ExternalField<3>{dipole_dict<3>(p, m, R)}(s.b0, nullptr, s.layout, 0.);
    std::size_t inside = 0;
    s.for_each_node(s.b0, [&](std::size_t c, auto const& x, double const b) {
        double r2 = 0;
        for (std::size_t d = 0; d < 3; ++d)
            r2 += (x[d] - p[d]) * (x[d] - p[d]);
        if (std::sqrt(r2) < R - s.layout.dx[0]) // the stencil's nodes within R too
        {
            ++inside;
            EXPECT_NEAR(b, 2 * m[c] / (4 * std::numbers::pi * R * R * R), 1e-14);
        }
    });
    EXPECT_GT(inside, 0u);
}

TEST(ExternalField, dipole_on_a_node_is_finite)
{
    Mesh<2> s{.5, 8};
    ExternalField<2>{dipole_dict<2>({2., 2.}, {1., 1.}, 0.)}(s.b0, nullptr, s.layout, 0.);
    s.for_each_node(
        s.b0, [&](std::size_t, auto const&, double const b) { EXPECT_TRUE(std::isfinite(b)); });
}

TEST(ExternalField, dipole_radius_is_checked)
{
    EXPECT_THROW(ExternalField<3>{dipole_dict<3>({1., 1., 1.}, {0., 0., 1.}, -1.)},
                 std::invalid_argument);
    EXPECT_THROW(ExternalField<3>{dipole_dict<3>({1., 1., 1.}, {0., 0., 1.}, NAN)},
                 std::invalid_argument);
    initializer::Dict no_radius;
    cppdict::add("external_field/type", static_cast<int>(ExternalFieldType::Dipole), no_radius);
    EXPECT_THROW(ExternalField<3>{no_radius}, std::runtime_error);
}

// div B0 = div curl A0: zero to round off on every cell
TEST(ExternalField, divergence_free)
{
    Mesh<3> s{.5, 12};
    ExternalField<3>{dipole_dict<3>({3.1, 2.9, 3.05}, {1., 2., 3.}, 0.)}(s.b0, nullptr, s.layout,
                                                                         0.);
    auto const divB = div(s.layout, s.b0);
    double Bmax = 0, divmax = 0;
    s.for_each_node(s.b0, [&](std::size_t, auto const&, double const b) {
        Bmax = std::max(Bmax, std::abs(b));
    });
    auto const gw = s.layout.ghost_width;
    damn::core::for_each_point(
        damn::core::Box<std::uint32_t, 3>{
            damn::core::Point<std::uint32_t, 3>{gw, gw, gw},
            damn::core::Point<std::uint32_t, 3>{gw + 11, gw + 11, gw + 11}},
        [&](auto const& ijk) { divmax = std::max(divmax, std::abs(divB(ijk))); });
    EXPECT_LT(divmax, 1e-12 * Bmax / s.layout.dx[0]);
}

// A0 = (0, 0, x y (1 + t)): B0 = (x (1 + t), -y (1 + t), 0), dB0/dt = (x, -y, 0), exact: A0 is
//  linear along each derivative
TEST(ExternalField, user_defined_follows_time)
{
    Mesh<3> s{.25, 8};
    ExternalField<3> const ef{user_dict(true)};
    EXPECT_TRUE(ef.depends_on_time());
    for (double const t : {0., .5})
    {
        ef(s.b0, &s.db0dt, s.layout, t);
        auto const expected = [](std::size_t c, auto const& x, double const f) {
            return c == 0 ? x[0] * f : c == 1 ? -x[1] * f : 0.;
        };
        s.for_each_node(s.b0, [&](std::size_t c, auto const& x, double const b) {
            EXPECT_NEAR(b, expected(c, x, 1 + t), 1e-13);
        });
        s.for_each_node(s.db0dt, [&](std::size_t c, auto const& x, double const b) {
            EXPECT_NEAR(b, expected(c, x, 1.), 1e-13);
        });
    }
}

TEST(ExternalField, static_user_defined)
{
    ExternalField<3> const ef{user_dict(false)};
    EXPECT_FALSE(ef.depends_on_time());
    EXPECT_FALSE(external_field_depends_on_time(user_dict(false)));
    EXPECT_TRUE(external_field_depends_on_time(user_dict(true)));
    EXPECT_TRUE(has_external_field(user_dict(false)));
    EXPECT_FALSE(has_external_field(initializer::Dict{}));
}

} // namespace plamn::core


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
