#include "plamn/core/data/grid/layout_defs.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/numerics/faraday/faraday_transformer.hpp"
#include "plamn/core/numerics/marder/marder.hpp"
#include "plamn/plamn_core.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/core/data/vecfield/test_vecfield_fixtures.hpp"

#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/centered_box.hpp"
#include "damn/core/geometry/point.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <random>
#include <vector>

using namespace plamn::core;

namespace
{
template<std::size_t dim_, std::size_t interp_>
struct Case
{
    static constexpr std::size_t dim    = dim_;
    static constexpr std::size_t interp = interp_;
};

// even numbers of cells (the Nyquist mode); two grids: mesh sizes differing in every direction,
//  and powers of two, on which the exact checks have no rounding
template<typename Case_t>
class MarderTest : public ::testing::Test
{
protected:
    static constexpr std::size_t dim = Case_t::dim;
    using Hybrid_t                   = PLAMN_Types<plamn::SimOpts{dim, Case_t::interp}>::Hybrid;
    using Layout_t                   = Hybrid_t::Layout_t;
    using Grid_t                     = Hybrid_t::Grid_t;
    auto static constexpr field_opts = TensorFieldOptions<Hybrid_t>{};
    using VecField_t                 = UsableVecField<field_opts>;
    static constexpr auto gw         = Layout_t::options.field_ghost_width;

    static constexpr std::array<int, 3> all_cells{16, 12, 10};
    static constexpr std::array<double, 3> general_dx{0.1, 0.13, 0.07};
    static constexpr std::array<double, 3> dyadic_dx{0.5, 0.25, 0.125};
    static constexpr double c2 = 4., dt = 0.01;

    // E, rho and B (for Faraday) on one periodic patch
    struct State
    {
        explicit State(std::array<double, 3> const& dx)
            : layout{make_layout(dx)}
        {
        }
        static Layout_t make_layout(std::array<double, 3> const& dx)
        {
            Layout_t L{};
            for (std::size_t d = 0; d < dim; ++d)
            {
                L.cells.upper[d] = all_cells[d] - 1;
                L.dx[d]          = dx[d];
            }
            return L;
        }
        Layout_t layout;
        VecField_t E{"E", layout, HybridQuantity::Vector::E};
        VecField_t B{"B", layout, HybridQuantity::Vector::B};
        VecField_t Bnew{"Bnew", layout, HybridQuantity::Vector::B};
        Grid_t rho{"rho", layout, HybridQuantity::Scalar::rho, 0.};
    };

    State general{general_dx};
    State dyadic{dyadic_dx};

    // fn(amr, local) on every node of f, ghosts included
    static void each_node(State const& s, auto const& f, auto&& fn)
    {
        damn::core::for_each_amr_local(s.layout, centered_ghost_box(s.layout, f), fn);
    }

    // the ghosts of a periodic domain of this one patch: the domain nodes one period away
    static void fill_periodic_ghosts(State const& s, auto& f)
    {
        auto const domain = centered_box(s.layout, f);
        each_node(s, f, [&](auto const& amr, auto const& local) {
            if (damn::core::isIn(amr, domain))
                return;
            auto source = amr;
            for (std::size_t d = 0; d < dim; ++d)
                if (source[d] < domain.lower[d])
                    source[d] += all_cells[d];
                else if (source[d] > domain.upper[d])
                    source[d] -= all_cells[d];
            f(local) = f(damn::core::amr_to_local(s.layout.cells, source, gw));
        });
    }

    // div E - c2 rho on rho's domain, written apart from the operator: dual node i - 1/2 has
    //  index i - 1
    static auto gauss_residual(State const& s)
    {
        std::vector<double> F;
        damn::core::for_each_amr_local(
            s.layout, centered_box(s.layout, s.rho), [&](auto const&, auto const& local) {
                double div = 0.;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    auto left = local;
                    --left[d];
                    div += (s.E[d](local) - s.E[d](left)) / s.layout.dx[d];
                }
                F.push_back(div - c2 * s.rho(local));
            });
        return F;
    }

    static double laplacian_eigenvalue(State const& s, std::array<int, dim> const& modes)
    {
        double lambda = 0.;
        for (std::size_t d = 0; d < dim; ++d)
        {
            auto const sinkdx = std::sin(std::numbers::pi * modes[d] / all_cells[d]);
            lambda += 4. / (s.layout.dx[d] * s.layout.dx[d]) * sinkdx * sinkdx;
        }
        return lambda;
    }

    // rho = -prod_d cos(k_d x_d + phase_d) / c2 and E = 0: F = prod_d cos(...)
    static void seed(State& s, std::array<int, dim> const& modes)
    {
        for (std::size_t c = 0; c < 3; ++c)
            std::fill(s.E[c].data(), s.E[c].data() + s.E[c].size(), 0.);
        each_node(s, s.rho, [&](auto const& amr, auto const& local) {
            auto const r = damn::core::coordinate(s.layout, s.rho, amr);
            double value = 1.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                auto const length = all_cells[d] * s.layout.dx[d];
                value *= std::cos(2 * std::numbers::pi * modes[d] / length * r[d] + 0.3 + d);
            }
            s.rho(local) = -value / c2;
        });
    }

    // n steps on a periodic domain: F after each is F0 times the amplification to that power
    static void check_amplification(State& s, Marder const& marder, double const g,
                                    int const nsteps)
    {
        auto const F0 = gauss_residual(s);
        for (int step = 1; step <= nsteps; ++step)
        {
            marder(s.layout, s.E, s.rho, dt);
            for (std::size_t c = 0; c < 3; ++c)
                fill_periodic_ghosts(s, s.E[c]);
            auto const F      = gauss_residual(s);
            auto const factor = std::pow(g, step);
            for (std::size_t n = 0; n < F.size(); ++n)
                ASSERT_NEAR(F[n], factor * F0[n], 1e-12 * std::max(1., std::abs(factor)))
                    << "step " << step << " node " << n;
        }
    }
};

using Cases = ::testing::Types<Case<1, 1>, Case<1, 2>, Case<1, 3>, Case<2, 1>, Case<2, 2>,
                               Case<2, 3>, Case<3, 1>, Case<3, 2>, Case<3, 3>>;
TYPED_TEST_SUITE(MarderTest, Cases);
} // namespace


// F = div E - c2 rho diffuses by the discrete Laplacian: a mode is multiplied each step by
//  g = 1 - d dt lambda_k, lambda_k = sum_i 4/dx_i^2 sin^2(k_i dx_i / 2)
TYPED_TEST(MarderTest, aResidualDecaysAtTheDiscreteLaplaciansRate)
{
    constexpr auto dim = TestFixture::dim;
    auto& s            = this->general;
    double const d     = marder_coefficient(s.layout, 0.4, this->dt);
    Marder const marder{this->c2, d};

    std::vector<std::array<int, dim>> all_modes;
    for (int const mode : {1, 3})
    {
        std::array<int, dim> modes{};
        modes[0] = mode;
        all_modes.push_back(modes);
    }
    std::array<int, dim> mixed;
    for (std::size_t i = 0; i < dim; ++i)
        mixed[i] = static_cast<int>(i) + 1;
    all_modes.push_back(mixed);

    for (auto const& modes : all_modes)
    {
        this->seed(s, modes);
        auto const g = 1. - d * this->dt * this->laplacian_eigenvalue(s, modes);
        this->check_amplification(s, marder, g, 5);
    }
}

// the correction is a discrete gradient: its discrete curl is zero, Faraday sees nothing; exactly
//  on the power of two grid, to rounding on the other
TYPED_TEST(MarderTest, theCorrectionHasNoCurl)
{
    for (auto* s : {&this->dyadic, &this->general})
    {
        // powers of two d and dt and integer rho on the dyadic grid: every operation exact
        bool const exact = s == &this->dyadic;
        double const dt  = exact ? 1. / 128 : this->dt;
        double const d   = exact ? 1. / 8 : marder_coefficient(s->layout, 0.25, dt);
        Marder const marder{this->c2, d};

        std::mt19937 gen{12};
        std::uniform_int_distribution<int> integers{-8, 8};
        for (std::size_t i = 0; i < s->rho.size(); ++i)
            s->rho.data()[i] = integers(gen);

        marder(s->layout, s->E, s->rho, dt); // E = 0 before: now the correction

        double max_E = 0.;
        for (std::size_t c = 0; c < 3; ++c)
        {
            auto const domain = centered_box(s->layout, s->E[c]);
            this->each_node(*s, s->E[c], [&](auto const& amr, auto const& local) {
                if (!damn::core::isIn(amr, domain))
                {
                    EXPECT_EQ(s->E[c](local), 0.) << "a ghost modified";
                }
                EXPECT_TRUE(std::isfinite(s->E[c](local))) << "a correction not finite";
                max_E = std::max(max_E, std::abs(s->E[c](local)));
            });
        }
        ASSERT_GT(max_E, 0.);

        FaradayTransformer{}(s->layout, s->B, s->E, s->Bnew, 1.); // Bnew = -curl E
        double max_curl = 0.;
        for (std::size_t c = 0; c < 3; ++c)
            damn::core::for_each_amr_local(
                s->layout, centered_box(s->layout, s->Bnew[c]),
                [&](auto const&, auto const& local) {
                    EXPECT_TRUE(std::isfinite(s->Bnew[c](local))) << "a curl not finite";
                    max_curl = std::max(max_curl, std::abs(s->Bnew[c](local)));
                });
        if (exact)
            EXPECT_EQ(max_curl, 0.);
        else
        {
            auto const min_dx = *std::min_element(s->layout.dx.begin(), s->layout.dx.end());
            EXPECT_LT(max_curl, 1e-14 * max_E / min_dx);
        }
    }
}

// a state with div E = c2 rho exactly is not modified, ghosts included
TYPED_TEST(MarderTest, aGaussExactStateIsUnchanged)
{
    constexpr auto dim = TestFixture::dim;
    auto& s            = this->dyadic;
    Marder const marder{this->c2, marder_coefficient(s.layout, 0.5, this->dt)};

    // E_c = slope_c i_c + a function of the other indices, multiples of 1/64: div E is
    //  sum_c slope_c / dx_c exactly, and so is c2 rho
    std::array<double, 3> const slopes{0.5, -0.25, 0.75};
    std::mt19937 gen{7};
    std::uniform_int_distribution<int> integers{-64, 64};
    double divE = 0.;
    for (std::size_t c = 0; c < 3; ++c)
    {
        auto& Ec = s.E[c];
        std::vector<double> transverse(Ec.size());
        for (auto& v : transverse)
            v = integers(gen) / 64.;
        this->each_node(s, Ec, [&](auto const&, auto const& local) {
            auto index   = local;
            double along = 0.;
            if (c < dim)
            {
                along    = slopes[c] * index[c];
                index[c] = 0; // the transverse part does not depend on i_c
            }
            Ec(local) = along + transverse[&Ec(index) - Ec.data()];
        });
        if (c < dim)
            divE += slopes[c] / s.layout.dx[c];
    }
    std::fill(s.rho.data(), s.rho.data() + s.rho.size(), divE / this->c2);

    std::array<std::vector<double>, 3> before;
    for (std::size_t c = 0; c < 3; ++c)
        before[c].assign(s.E[c].data(), s.E[c].data() + s.E[c].size());

    marder(s.layout, s.E, s.rho, this->dt);

    for (std::size_t c = 0; c < 3; ++c)
        EXPECT_EQ(std::memcmp(before[c].data(), s.E[c].data(), before[c].size() * sizeof(double)),
                  0)
            << c << " modified";
}

// the Nyquist mode in every direction has lambda = sum_i 4/dx_i^2, so g = 1 - 2 s with
//  s = d dt sum_i 2/dx_i^2: s = 1 is marginal (g = -1), s > 1 grows
TYPED_TEST(MarderTest, theStabilityLimit)
{
    constexpr auto dim = TestFixture::dim;
    auto& s            = this->general;
    std::array<int, dim> nyquist;
    for (std::size_t i = 0; i < dim; ++i)
        nyquist[i] = this->all_cells[i] / 2;

    for (double const strength : {1., 1.05})
    {
        double const d = marder_coefficient(s.layout, strength, this->dt);
        this->seed(s, nyquist);
        auto const g = 1. - d * this->dt * this->laplacian_eigenvalue(s, nyquist);
        EXPECT_NEAR(g, 1. - 2. * strength, 1e-14);
        this->check_amplification(s, Marder{this->c2, d}, g, 40);
    }
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
