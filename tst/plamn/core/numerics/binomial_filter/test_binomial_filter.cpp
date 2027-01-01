#include "plamn/core/data/grid/layout_defs.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/numerics/binomial_filter/binomial_filter.hpp"
#include "plamn/plamn_core.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/core/data/vecfield/test_vecfield_fixtures.hpp"

#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/geometry/box.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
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

// even numbers of cells (the Nyquist mode), mesh sizes differing in every direction
template<typename Case_t>
class BinomialFilterTest : public ::testing::Test
{
protected:
    static constexpr std::size_t dim = Case_t::dim;
    using Hybrid_t                   = PLAMN_Types<plamn::SimOpts{dim, Case_t::interp}>::Hybrid;
    using Layout_t                   = Hybrid_t::Layout_t;
    auto static constexpr field_opts = TensorFieldOptions<Hybrid_t>{};
    using VecField_t                 = UsableVecField<field_opts>;

    static constexpr std::array<double, 3> all_dx{0.1, 0.13, 0.07};
    static constexpr std::array<int, 3> all_cells{16, 12, 10};

    static Layout_t make_layout()
    {
        Layout_t L{};
        for (std::size_t d = 0; d < dim; ++d)
        {
            L.cells.upper[d] = all_cells[d] - 1;
            L.dx[d]          = all_dx[d];
        }
        return L;
    }

    Layout_t layout = make_layout();
    // J and B: every Yee centering, dual and primal in each direction
    VecField_t J{"J", layout, HybridQuantity::Vector::J};
    VecField_t B{"B", layout, HybridQuantity::Vector::B};

    double length(std::size_t d) const { return all_cells[d] * all_dx[d]; }

    // fn(amr, local) on every node, ghosts included
    void each_node(auto const& f, auto&& fn) const
    {
        damn::core::for_each_amr_local(layout, centered_ghost_box(layout, f), fn);
    }

    bool in_domain(auto const& f, auto const& amr) const
    {
        return damn::core::isIn(amr, centered_box(layout, f));
    }

    void fill(auto& f, auto&& fn) const
    {
        each_node(f, [&](auto const& amr, auto const& local) {
            f(local) = fn(damn::core::coordinate(layout, f, amr));
        });
    }

    auto copy(auto const& f) const { return std::vector<double>(f.data(), f.data() + f.size()); }

    // prod_d cos(k_d x_d + phase_d), k_d = 2 pi modes_d / L_d
    auto cosine(std::array<int, dim> const& modes) const
    {
        return [this, modes](auto const& r) {
            double value = 1.;
            for (std::size_t d = 0; d < dim; ++d)
                value *= std::cos(2 * std::numbers::pi * modes[d] / length(d) * r[d] + 0.3 + d);
            return value;
        };
    }

    // prod_d cos^2(k_d dx_d / 2): one pass's transfer function
    double transfer(std::array<int, dim> const& modes) const
    {
        double t = 1.;
        for (std::size_t d = 0; d < dim; ++d)
            t *= std::pow(std::cos(std::numbers::pi * modes[d] / all_cells[d]), 2);
        return t;
    }

    // the domain multiplied by the transfer function, the ghosts untouched
    void check_filtered(auto const& f, std::vector<double> const& before,
                        std::array<int, dim> const& modes) const
    {
        auto const t = transfer(modes);
        each_node(f, [&](auto const& amr, auto const& local) {
            auto const i = &f(local) - f.data();
            if (in_domain(f, amr))
                EXPECT_NEAR(f(local), t * before[i], 1e-14) << f.name() << " " << amr;
            else
                EXPECT_EQ(f(local), before[i]) << f.name() << " ghost " << amr;
        });
    }

    void check_cosine(auto& f, std::array<int, dim> const& modes)
    {
        fill(f, cosine(modes));
        auto const before = copy(f);
        BinomialFilter{}(layout, f);
        check_filtered(f, before, modes);
    }
};

using Cases = ::testing::Types<Case<1, 1>, Case<1, 2>, Case<1, 3>, Case<2, 1>, Case<2, 2>,
                               Case<2, 3>, Case<3, 1>, Case<3, 2>, Case<3, 3>>;
TYPED_TEST_SUITE(BinomialFilterTest, Cases);
} // namespace


// along each direction alone: low modes and the Nyquist mode, which one pass removes
TYPED_TEST(BinomialFilterTest, transferAlongEachDirection)
{
    constexpr auto dim = TestFixture::dim;
    for (auto* vecfield : {&this->J, &this->B})
        for (std::size_t c = 0; c < 3; ++c)
            for (std::size_t d = 0; d < dim; ++d)
                for (int const mode : {1, 3, this->all_cells[d] / 2})
                {
                    std::array<int, dim> modes{};
                    modes[d] = mode;
                    this->check_cosine((*vecfield)[c], modes);
                }
}

// along every direction at once: the tensor product, edges and corners included
TYPED_TEST(BinomialFilterTest, transferAlongAllDirections)
{
    constexpr auto dim = TestFixture::dim;
    std::array<int, dim> modes;
    for (std::size_t d = 0; d < dim; ++d)
        modes[d] = static_cast<int>(d) + 1;
    for (auto* vecfield : {&this->J, &this->B})
        for (std::size_t c = 0; c < 3; ++c)
            this->check_cosine((*vecfield)[c], modes);
}

TYPED_TEST(BinomialFilterTest, aConstantIsUnchanged)
{
    for (std::size_t c = 0; c < 3; ++c)
    {
        auto& f = this->J[c];
        this->fill(f, [](auto const&) { return 1.7; });
        BinomialFilter{}(this->layout, f);
        this->each_node(f, [&](auto const&, auto const& local) {
            EXPECT_DOUBLE_EQ(f(local), 1.7) << f.name();
        });
    }
}

// on_components filters each component
TYPED_TEST(BinomialFilterTest, aVecFieldsComponentsAreEachFiltered)
{
    constexpr auto dim = TestFixture::dim;
    std::array<std::array<int, dim>, 3> modes;
    std::array<std::vector<double>, 3> before;
    for (std::size_t c = 0; c < 3; ++c)
    {
        for (std::size_t d = 0; d < dim; ++d)
            modes[c][d] = static_cast<int>((c + d) % 3) + 1;
        this->fill(this->J[c], this->cosine(modes[c]));
        before[c] = this->copy(this->J[c]);
    }
    BinomialFilter{}.on_components(this->layout, this->J);
    for (std::size_t c = 0; c < 3; ++c)
        this->check_filtered(this->J[c], before[c], modes[c]);
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
