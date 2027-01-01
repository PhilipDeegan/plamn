#include "plamn/core/data/grid/layout_defs.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/numerics/ampere/ampere_transformer.hpp"
#include "plamn/core/numerics/ampere_maxwell/ampere_maxwell.hpp"
#include "plamn/plamn_core.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/core/data/vecfield/test_vecfield_fixtures.hpp"

#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"

#include "gtest/gtest.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

using namespace plamn::core;

namespace
{
template<std::size_t dim>
struct AmpereMaxwellCase
{
    using Hybrid_t                   = PLAMN_Types<plamn::SimOpts{dim, 1}>::Hybrid;
    using Layout_t                   = Hybrid_t::Layout_t;
    auto static constexpr field_opts = TensorFieldOptions<Hybrid_t>{};
    using VecField_t                 = UsableVecField<field_opts>;

    static auto layout()
    {
        using Box_t = damn::core::Box<int, dim>;
        if constexpr (dim == 1)
            return Layout_t{Box_t{{0}, {19}}, {0.1}, {}};
        else if constexpr (dim == 2)
            return Layout_t{Box_t{{0, 0}, {19, 11}}, {0.1, 0.2}, {}};
        else
            return Layout_t{Box_t{{0, 0, 0}, {11, 9, 7}}, {0.1, 0.2, 0.3}, {}};
    }

    // E after one Ampere-Maxwell update: 1 + dt c2 (curl B - J) on its domain, ghosts left at 1
    static void run()
    {
        auto const L = layout();
        VecField_t B{"B", L, HybridQuantity::Vector::B}, J{"J", L, HybridQuantity::Vector::J},
            E{"E", L, HybridQuantity::Vector::E}, curlB{"curlB", L, HybridQuantity::Vector::J};
        for (std::size_t c = 0; c < 3; ++c)
        {
            for (std::size_t i = 0; i < B[c].size(); ++i)
                B[c].data()[i] = std::sin(0.3 * i + c);
            for (std::size_t i = 0; i < J[c].size(); ++i)
                J[c].data()[i] = std::cos(0.2 * i - c);
            for (std::size_t i = 0; i < E[c].size(); ++i)
                E[c].data()[i] = 1.;
        }
        AmpereTransformer<>{}(L, B, curlB);

        double constexpr dt = 0.01, c2 = 25.;
        AmpereMaxwellTransformer{}(L, B, J, E, dt, c2);

        for (std::size_t c = 0; c < 3; ++c)
        {
            auto const domain   = AmpereMaxwellTransformer::box_for(L, E[c]);
            std::size_t updated = 0;
            damn::core::for_each_point(domain, [&](auto const& ijk) {
                ++updated;
                EXPECT_NEAR(E[c](ijk), 1. + dt * c2 * (curlB[c](ijk) - J[c](ijk)), 1e-12)
                    << c << " " << ijk;
            });
            EXPECT_EQ(updated, domain.size());
            EXPECT_DOUBLE_EQ(E[c].data()[0], 1.); // a ghost
        }
    }
};
} // namespace

TEST(AmpereMaxwell, advancesEOnItsDomain1D)
{
    AmpereMaxwellCase<1>::run();
}
TEST(AmpereMaxwell, advancesEOnItsDomain2D)
{
    AmpereMaxwellCase<2>::run();
}
TEST(AmpereMaxwell, advancesEOnItsDomain3D)
{
    AmpereMaxwellCase<3>::run();
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
