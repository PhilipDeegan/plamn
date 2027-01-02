// the ions' E under resistivity (core/numerics/ion_friction): E - eta curl(B) on the whole ghost
//  box, curl(B) one layer in on its outer layer along the other directions than the component's;
//  tiled as untiled

#include "plamn/core/def.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"
#include "plamn/core/numerics/ampere/ampere_transformer.hpp"
#include "plamn/core/numerics/ion_friction/ion_friction_transformer.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/core/data/electromag/test_electromag_fixtures.hpp"
#include "tst/plamn/core/data/grid/test_layout_fixtures.hpp"
#include "tst/plamn/core/data/vecfield/test_vecfield_fixtures.hpp"

#include "damn/amr/untiled.hpp"
#include "damn/core/data/grid/tensorfield.hpp"
#include "damn/core/geometry/box_spans.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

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

// index p clamped into box, but along skip
auto clamped(auto p, auto const& box, std::size_t const skip = 3)
{
    for (std::size_t d = 0; d < p.size(); ++d)
        if (d != skip)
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
//  outer layer along the other directions than the component's (J on the ghost box less 1:
//  AmpereMode::ShrinkedGhost). On the outer layer along its own only, curl(B) itself: Ampere's
//  box stops short of it, curl_c has no derivative along c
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
    auto const curlB    = curl(patch->layout, patch->em.B);
    std::size_t n_outer = 0, n_own_axis = 0;
    for (std::size_t c = 0; c < 3; ++c)
    {
        auto const box   = ghost_box(patch->layout, patch->Eions[c]);
        auto const inner = damn::core::shrink(box, one);
        damn::core::for_each_point(box, [&](auto const& p) {
            auto const q = clamped(p, inner, c);
            n_outer += q != p;
            auto const J_c = [&] {
                if (auto const q_in = clamped(q, inner); q_in != q)
                {
                    ++n_own_axis;
                    return c == 0 ? curlB.x(q) : c == 1 ? curlB.y(q) : curlB.z(q);
                }
                return patch->J[c](q);
            }();
            EXPECT_DOUBLE_EQ(patch->Eions[c](p), patch->em.E[c](p) - eta * J_c)
                << "component " << c;
        });
    }
    EXPECT_GT(n_outer, 0u);
    EXPECT_GT(n_own_axis, 0u);
}

// fn(an untiled copy of each field), each written back into every tile's ghost box after it (as
//  the solver's leases are, advance.hpp's ion_push_field_level)
void with_untiled_copies(auto&& fn)
{
    fn();
}
void with_untiled_copies(auto&& fn, auto& field, auto&... fields)
{
    damn::amr::modify_untiled(field, [&](auto& copy) {
        with_untiled_copies([&](auto&... copies) { fn(copy, copies...); }, fields...);
    });
}

auto vector_of(auto& x, auto& y, auto& z)
{
    using Field_t = std::remove_cvref_t<decltype(x)>;
    return damn::core::basic::TensorField<Field_t, 1>{std::array<Field_t, 3>{x, y, z}};
}

// tiled, on untiled copies written back into the tiles: the untiled values at every point of
//  every tile's ghost box, inner ghosts and outer layers too (a tile's particles read them)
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
    auto& E = cmp->em.E;
    auto& B = cmp->em.B;
    auto& I = cmp->Eions;
    with_untiled_copies(
        [&](auto& ex, auto& ey, auto& ez, auto& bx, auto& by, auto& bz, auto& ix, auto& iy,
            auto& iz) {
            auto Eions = vector_of(ix, iy, iz);
            friction(cmp->layout, vector_of(ex, ey, ez), vector_of(bx, by, bz), Eions);
        },
        E[0], E[1], E[2], B[0], B[1], B[2], I[0], I[1], I[2]);

    std::size_t n_diff = 0, n = 0;
    for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t ti = 0; ti < tile_count(cmp->Eions[c]); ++ti)
        {
            auto const& tl = tile_layout(cmp->Eions[c], ti);
            auto const& tf = tile_at(cmp->Eions[c], ti);
            damn::core::for_each_point(ghost_box(tl, tf), [&](auto const& p) {
                auto const q = damn::core::to_local(ref->layout, damn::core::to_amr(tl, p));
                n_diff += std::abs(tf(p) - ref->Eions[c](q)) > 1e-15;
                ++n;
            });
        }
    EXPECT_GT(n, 0u);
    EXPECT_EQ(n_diff, 0u) << n_diff << " of " << n << " tile points differ";
}

} // namespace plamn::core

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
