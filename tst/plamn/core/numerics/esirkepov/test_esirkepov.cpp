#include "plamn/core/data/grid/layout_defs.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/numerics/esirkepov/esirkepov.hpp"
#include "plamn/plamn_core.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/core/data/vecfield/test_vecfield_fixtures.hpp"

#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace plamn::core;

namespace
{
template<std::size_t dim>
struct TestParticle
{
    double weight_;
    std::array<int, dim> iCell_;
    std::array<double, dim> delta_;
    std::array<double, 3> v_;

    auto weight() const { return weight_; }
    auto& iCell() const { return iCell_; }
    auto& delta() const { return delta_; }
    auto& v() const { return v_; }
};

template<std::size_t dim_, std::size_t order_>
struct Case
{
    static constexpr std::size_t dim   = dim_;
    static constexpr std::size_t order = order_;
};

// cells and mesh sizes differing in every direction (an exchanged direction shows), the patch not
//  at AMR index 0 (the local index arithmetic checked)
template<typename Case_t>
class EsirkepovTest : public ::testing::Test
{
protected:
    static constexpr std::size_t dim   = Case_t::dim;
    static constexpr std::size_t order = Case_t::order;
    using Hybrid_t                     = PLAMN_Types<plamn::SimOpts{dim, order}>::Hybrid;
    using Layout_t                     = Hybrid_t::Layout_t;
    using Grid_t                       = Hybrid_t::Grid_t;
    auto static constexpr field_opts   = TensorFieldOptions<Hybrid_t>{};
    using VecField_t                   = UsableVecField<field_opts>;
    static constexpr auto gw           = Layout_t::options.field_ghost_width;

    static constexpr std::array<double, 3> all_dx{0.1, 0.13, 0.07};
    static constexpr std::array<int, 3> all_cells{20, 17, 13};
    static constexpr std::array<int, 3> all_lower{37, -12, 5};
    static constexpr double dt = 0.01, charge = -1., weight = 0.01;

    static Layout_t make_layout()
    {
        Layout_t L{};
        for (std::size_t d = 0; d < dim; ++d)
        {
            L.cells.lower[d] = all_lower[d];
            L.cells.upper[d] = all_lower[d] + all_cells[d] - 1;
            L.dx[d]          = all_dx[d];
            L.origin[d]      = all_lower[d] * all_dx[d];
        }
        return L;
    }

    Layout_t layout            = make_layout();
    std::array<double, dim> dx = layout.dx;
    VecField_t J{"J", layout, HybridQuantity::Vector::J};
    Grid_t rho0{"rho0", layout, HybridQuantity::Scalar::rho, 0.};
    Grid_t rho1{"rho1", layout, HybridQuantity::Scalar::rho, 0.};
    std::vector<TestParticle<dim>> particles;
    Esirkepov<dim, order> esirkepov;

    EsirkepovTest()
    {
        for (std::size_t c = 0; c < 3; ++c)
            J[c].zero();
    }

    auto to_local() const
    {
        return [lower = layout.cells.lower](auto const& amr) { return amr - lower + int{gw}; };
    }

    // anywhere in the domain, |v_d| dt < courant dx_d in every direction
    void load_random(std::size_t const n, double const courant, std::uint64_t const seed = 1234)
    {
        std::mt19937_64 gen{seed};
        std::uniform_real_distribution<double> unit{0., 1.};
        for (std::size_t i = 0; i < n; ++i)
        {
            TestParticle<dim> p{weight, {}, {}, {}};
            for (std::size_t d = 0; d < dim; ++d)
            {
                std::uniform_int_distribution<int> cell{all_lower[d],
                                                        all_lower[d] + all_cells[d] - 1};
                p.iCell_[d] = cell(gen);
                p.delta_[d] = unit(gen);
            }
            for (std::size_t c = 0; c < 3; ++c)
                p.v_[c] = courant * all_dx[c] / dt * (2 * unit(gen) - 1);
            particles.push_back(p);
        }
    }

    // rho at the segment's two ends, the current over it
    void deposit_all(double const back = 1., double const front = 1.)
    {
        esirkepov.charge(particles, rho0, to_local(), dx, charge, -back * dt / 2);
        esirkepov.charge(particles, rho1, to_local(), dx, charge, front * dt / 2);
        esirkepov.current(particles, J, to_local(), dx, charge, dt, back, front);
    }

    static double sum(auto const& field)
    {
        double s = 0;
        for (std::size_t i = 0; i < field.size(); ++i)
            s += field.data()[i];
        return s;
    }

    // the largest |d rho / dt + div J| on the primal nodes every dual neighbour exists for: dual
    //  node i between primal nodes i and i + 1 in its direction
    double max_continuity_residual(double const duration) const
    {
        double residual = 0;
        damn::core::for_each_point(
            damn::core::Box<std::uint32_t, dim>{{}, damn::core::Point{rho0.shape()} - 1u},
            [&](auto const& node) {
                for (std::size_t d = 0; d < dim; ++d)
                    if (node[d] < 1 or node[d] >= J[d].shape()[d])
                        return;
                double div = 0;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    auto left = node;
                    --left[d];
                    div += (J[d](node) - J[d](left)) / dx[d];
                }
                auto const term = std::abs((rho1(node) - rho0(node)) / duration + div);
                residual        = std::isfinite(term) ? std::max(residual, term)
                                                      : std::numeric_limits<double>::infinity();
            });
        return residual;
    }

    // the current's scale: q w n |v| / (cell volume) at the largest velocity
    double scale() const
    {
        double volume = 1;
        for (std::size_t d = 0; d < dim; ++d)
            volume *= dx[d];
        return std::abs(charge) * weight * particles.size() * 0.5 / dt / volume;
    }
};

using Cases = ::testing::Types<Case<1, 1>, Case<1, 2>, Case<1, 3>, Case<2, 1>, Case<2, 2>,
                               Case<2, 3>, Case<3, 1>, Case<3, 2>, Case<3, 3>>;
TYPED_TEST_SUITE(EsirkepovTest, Cases);
} // namespace


// (rho^{n+1/2} - rho^{n-1/2}) / dt + div J = 0 on every primal node, to round off: the leapfrog's
//  segment (back = front = 1) and the start up's (back = 1, front = 0)
TYPED_TEST(EsirkepovTest, continuityToRoundOff)
{
    this->load_random(200, 0.9);
    for (auto const [back, front] : {std::array{1., 1.}, std::array{1., 0.}})
    {
        for (std::size_t c = 0; c < 3; ++c)
            this->J[c].zero();
        this->rho0.zero();
        this->rho1.zero();
        this->deposit_all(back, front);
        auto const duration = (back + front) * this->dt / 2;
        EXPECT_LT(this->max_continuity_residual(duration), 1e-11 * this->scale())
            << back << " " << front;
    }
}

TYPED_TEST(EsirkepovTest, aParticleAtRestHasNoCurrent)
{
    this->load_random(50, 0.);
    this->deposit_all();
    for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t i = 0; i < this->J[c].size(); ++i)
            EXPECT_EQ(this->J[c].data()[i], 0.) << c;
    EXPECT_NEAR(this->sum(this->rho0), this->charge * this->weight * 50, 1e-12);
}

// the sum over nodes of J_c is q w v_c summed over the particles: the first moment kept
TYPED_TEST(EsirkepovTest, theTotalCurrentIsTheParticlesMoment)
{
    this->load_random(100, 0.8);
    this->deposit_all();
    for (std::size_t c = 0; c < 3; ++c)
    {
        double moment = 0;
        for (auto const& p : this->particles)
            moment += this->charge * p.weight_ * p.v_[c];
        EXPECT_NEAR(this->sum(this->J[c]), moment, 1e-10 * std::max(1., std::abs(moment))) << c;
    }
}

// a cell or more in dt along a direction of the grid throws, not along one it does not resolve
TYPED_TEST(EsirkepovTest, aFastParticleThrows)
{
    constexpr auto dim = TestFixture::dim;
    for (std::size_t d = 0; d < 3; ++d)
    {
        this->particles.clear();
        this->load_random(1, 0.);
        this->particles[0].v_[d] = 1.01 * this->all_dx[d] / this->dt;
        if (d < dim)
            EXPECT_THROW(this->deposit_all(), std::runtime_error) << d;
        else
            EXPECT_NO_THROW(this->deposit_all()) << d;
    }
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
