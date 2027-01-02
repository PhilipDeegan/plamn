// the ions' E under resistivity (core/numerics/ion_friction): E - eta curl(B) on the whole ghost
//  box, curl(B) one layer in on its outer layer; tiled as untiled where its particles read

#include "plamn/core/def.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"
#include "plamn/core/numerics/ampere/ampere_transformer.hpp"
#include "plamn/core/numerics/ion_friction/ion_friction_transformer.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/core/data/electromag/test_electromag_fixtures.hpp"
#include "tst/plamn/core/data/grid/test_layout_fixtures.hpp"
#include "tst/plamn/core/data/vecfield/test_vecfield_fixtures.hpp"

#include "damn/core/geometry/box_spans.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace plamn::core
{
double constexpr static eta = 0.7;

template<std::size_t dim, auto layout_mode = LayoutMode::AoSMapped>
struct FrictionPatch
{
    auto constexpr static opts
        = SimOpts{.dimension = dim, .interp_order = 1, .layout_mode = layout_mode};
    using Types                      = PLAMN_Types<opts>;
    using Layout_t                   = Types::Hybrid::Layout_t;
    auto constexpr static field_opts = TensorFieldOptions<typename Types::Hybrid>{};

    FrictionPatch(Layout_t const& layout_)
        : layout{layout_}
    {
    }

    Layout_t layout;
    UsableElectromag<field_opts> em{layout};
    UsableVecField<field_opts> J{"J", layout, HybridQuantity::Vector::J, 0};
    UsableVecField<field_opts> Eions{"EMIons_E", layout, HybridQuantity::Vector::E, 0};
};

// index p clamped into box
auto clamped(auto p, auto const& box)
{
    for (std::size_t d = 0; d < p.size(); ++d)
        p[d] = std::clamp(p[d], box.lower[d], box.upper[d]);
    return p;
}

template<typename Dim>
struct IonFrictionTest : public ::testing::Test
{
};

using Dims
    = testing::Types<std::integral_constant<std::size_t, 1>, std::integral_constant<std::size_t, 2>,
                     std::integral_constant<std::size_t, 3>>;
TYPED_TEST_SUITE(IonFrictionTest, Dims, );

// every point of each component's ghost box: E - eta J, J = curl(B) there, or one layer in on the
//  outer layer (J on the ghost box less 1: AmpereMode::ShrinkedGhost)
TYPED_TEST(IonFrictionTest, isEMinusEtaCurlB)
{
    auto constexpr dim = TypeParam::value;
    using Patch        = FrictionPatch<dim>;
    TestLayout<typename Patch::Layout_t> const layout{8};
    auto patch = std::make_unique<Patch>(layout);

    AmpereTransformer<>{}(patch->layout, patch->em.B, patch->J);
    IonFrictionTransformer{eta}(patch->layout, patch->em.E, patch->em.B, patch->Eions);

    auto const one
        = damn::core::Point<std::uint32_t, dim>{mkn::kul::ConstArray<std::uint32_t, dim>(1)};
    std::size_t n_outer = 0;
    for (std::size_t c = 0; c < 3; ++c)
    {
        auto const box   = ghost_box(patch->layout, patch->Eions[c]);
        auto const inner = damn::core::shrink(box, one);
        damn::core::for_each_point(box, [&](auto const& p) {
            auto const q = clamped(p, inner);
            n_outer += q != p;
            EXPECT_DOUBLE_EQ(patch->Eions[c](p), patch->em.E[c](p) - eta * patch->J[c](q))
                << "component " << c;
        });
    }
    EXPECT_GT(n_outer, 0u);
}

// tiled, each tile's on its own ghost box from its B ghosts (the solver's valid by the push: the
//  average is over every tile's buffer): the untiled values
TEST(IonFrictionTiledTest, isUntiled)
{
    auto constexpr dim            = 2;
    using Ref                     = FrictionPatch<dim>;
    using Cmp                     = FrictionPatch<dim, LayoutMode::AoSCMTS>;
    std::uint32_t constexpr cells = 20;
    TestLayout<typename Ref::Layout_t> const ref_layout{cells};
    TestLayout<typename Cmp::Layout_t> const cmp_layout{cells};
    auto ref = std::make_unique<Ref>(ref_layout);
    auto cmp = std::make_unique<Cmp>(cmp_layout);
    ASSERT_GT(tile_count(cmp->Eions), 1u);

    IonFrictionTransformer const friction{eta};
    friction(ref->layout, ref->em.E, ref->em.B, ref->Eions);
    for (std::size_t ti = 0; ti < tile_count(cmp->Eions); ++ti)
        friction.on_tile(ti, cmp->em.E, cmp->em.B, cmp->Eions);

    // every tile's ghost box, inner ghosts too, but its outer layer where the patch goes on past
    //  it: curl(B) there is the tile's one layer in, not the patch's. No particle of the tile
    //  reads it (a tile's particles are in its cells, the stencil reaches under the ghost width)
    std::size_t n_diff = 0, n = 0, n_unread = 0;
    for (std::size_t c = 0; c < 3; ++c)
    {
        auto const patch_box = ghost_box(ref->layout, ref->Eions[c]);
        for (std::size_t ti = 0; ti < tile_count(cmp->Eions[c]); ++ti)
        {
            auto const& tl      = tile_layout(cmp->Eions[c], ti);
            auto const& tf      = tile_at(cmp->Eions[c], ti);
            auto const tile_box = ghost_box(tl, tf);
            damn::core::for_each_point(tile_box, [&](auto const& p) {
                auto const q = damn::core::to_local(ref->layout, damn::core::to_amr(tl, p));
                bool unread  = false;
                for (std::size_t d = 0; d < dim; ++d)
                    unread |= (p[d] == tile_box.lower[d] and q[d] != patch_box.lower[d])
                              or (p[d] == tile_box.upper[d] and q[d] != patch_box.upper[d]);
                if (unread)
                    return void(++n_unread);
                n_diff += std::abs(tf(p) - ref->Eions[c](q)) > 1e-15;
                ++n;
            });
        }
    }
    EXPECT_GT(n_unread, 0u);
    EXPECT_EQ(n_diff, 0u) << n_diff << " of " << n << " tile points differ";
}

} // namespace plamn::core

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
