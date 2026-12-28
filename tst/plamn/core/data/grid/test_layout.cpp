#include "plamn/core/def.hpp"
// expected values worked out by hand from the Yee definitions

#include "plamn/core/models/quantities/hybrid_quantities.hpp"
#include "plamn/core/numerics/boundary_condition/field_boundary_condition.hpp"

#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/centered_box.hpp"
#include "damn/core/geometry/point.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstdint>

namespace plamn::core
{
namespace
{
    auto constexpr P = Centering::primal;
    auto constexpr D = Centering::dual;

    using C3 = std::array<Centering, 3>;

    template<typename T, std::size_t dim>
    auto box(std::array<T, dim> const& lower, std::array<T, dim> const& upper)
    {
        return damn::core::Box<T, dim>{lower, upper};
    }

    template<typename T, std::size_t dim>
    auto point(std::array<T, dim> const& p)
    {
        return damn::core::Point<T, dim>{p};
    }

    // n cells, gw ghosts, per direction
    std::uint32_t constexpr n  = 10;
    std::uint32_t constexpr gw = 2;
} // namespace


// Yee: B on faces, E and J on edges, moments on primal nodes
using S = HybridQuantity::Scalar;
static_assert(quantity(S::Bx).centering == C3{P, D, D});
static_assert(quantity(S::By).centering == C3{D, P, D});
static_assert(quantity(S::Bz).centering == C3{D, D, P});
static_assert(quantity(S::Ex).centering == C3{D, P, P});
static_assert(quantity(S::Ey).centering == C3{P, D, P});
static_assert(quantity(S::Ez).centering == C3{P, P, D});
static_assert(quantity(S::Jx).centering == C3{D, P, P});
static_assert(quantity(S::Jy).centering == C3{P, D, P});
static_assert(quantity(S::Jz).centering == C3{P, P, D});
static_assert(quantity(S::rho).centering == C3{P, P, P});
static_assert(quantity(S::Vx).centering == C3{P, P, P});
static_assert(quantity(S::P).centering == C3{P, P, P});
static_assert(quantity(S::Mxy).centering == C3{P, P, P});


TEST(Layout, allocShapeOfBx3D)
{
    auto const cells = box<int, 3>({0, 0, 0}, {9, 7, 5});
    EXPECT_EQ(alloc_shape(cells, quantity(S::Bx).centering, gw),
              (std::array<std::uint32_t, 3>{15, 12, 10}));
}


// ghosts mirrored across the physical boundary, local index space
TEST(Layout, boundaryMirrored)
{
    // lower boundary sits on primal node 2, dual nodes 1 and 2 straddle it
    EXPECT_EQ(boundary_mirrored(P, Side::Lower, n, gw, 1), 3u);
    EXPECT_EQ(boundary_mirrored(P, Side::Lower, n, gw, 0), 4u);
    EXPECT_EQ(boundary_mirrored(D, Side::Lower, n, gw, 1), 2u);
    EXPECT_EQ(boundary_mirrored(D, Side::Lower, n, gw, 0), 3u);

    // upper boundary sits on primal node 12, dual nodes 11 and 12 straddle it
    EXPECT_EQ(boundary_mirrored(P, Side::Upper, n, gw, 13), 11u);
    EXPECT_EQ(boundary_mirrored(P, Side::Upper, n, gw, 14), 10u);
    EXPECT_EQ(boundary_mirrored(D, Side::Upper, n, gw, 12), 11u);
    EXPECT_EQ(boundary_mirrored(D, Side::Upper, n, gw, 13), 10u);
}


// damn::core::PatchLayout: the same 2D patch, through quantities instead of centerings
namespace
{
    struct TestOptions
    {
        std::size_t dimension;
        std::uint32_t field_ghost_width;
    };

    struct HasBx // stands in for a field
    {
        auto physicalQuantity() const { return S::Bx; }
    };
} // namespace

using Layout_t = damn::core::PatchLayout<TestOptions{2, gw}>;

static_assert(centering<2>(S::Bx) == std::array{P, D});
static_assert(centering<2>(HybridQuantity::Vector::E)
              == std::array{std::array{D, P}, std::array{P, D}, std::array{P, P}});

class PatchLayout2D : public ::testing::Test
{
protected:
    Layout_t const L{box<int, 2>({5, -3}, {14, 4}), {0.1, 0.2}, {0.5, -0.6}, 1};
};

TEST_F(PatchLayout2D, centeringFromQuantityOrField)
{
    EXPECT_EQ(centering(L, S::Bx), (std::array{P, D}));
    EXPECT_EQ(centering(L, HasBx{}), (std::array{P, D}));
    EXPECT_EQ(centering(L, S::rho), (std::array{P, P}));
}

TEST_F(PatchLayout2D, sizesAndBoxes)
{
    EXPECT_EQ(cell_count(L), (std::array<std::uint32_t, 2>{10, 8}));
    EXPECT_EQ(physical_nodes(L, S::Bx), (std::array<std::uint32_t, 2>{11, 8}));
    EXPECT_EQ(alloc_shape(L, HasBx{}), (std::array<std::uint32_t, 2>{15, 12}));
    EXPECT_EQ(alloc_shape(L, S::rho), (std::array<std::uint32_t, 2>{15, 13}));
    EXPECT_EQ(domain_box(L, S::Bx), (box<std::uint32_t, 2>({2, 2}, {12, 9})));
    EXPECT_EQ(ghost_box(L, S::Bx), (box<std::uint32_t, 2>({0, 0}, {14, 11})));
    EXPECT_EQ(centered_box(L, S::Bx), (box<int, 2>({5, -3}, {15, 4})));
    EXPECT_EQ(centered_ghost_box(L, S::Bx), (box<int, 2>({3, -5}, {17, 6})));
}

TEST_F(PatchLayout2D, indexSpaces)
{
    EXPECT_EQ(to_local(L, point<int, 2>({5, -3})), (point<std::uint32_t, 2>({2, 2})));
    EXPECT_EQ(to_amr(L, point<std::uint32_t, 2>({14, 11})), (point<int, 2>({17, 6})));
    EXPECT_EQ(to_local(L, centered_ghost_box(L, S::Bx)), ghost_box(L, S::Bx));

    std::size_t n_points = 0;
    for_each_amr_local(L, centered_box(L, S::Bx), [&](auto const& amr, auto const& lcl) {
        EXPECT_EQ(to_local(L, amr), lcl);
        ++n_points;
    });
    EXPECT_EQ(n_points, 11u * 8u);
}

TEST_F(PatchLayout2D, physicalSpace)
{
    auto const x = coordinate(L, S::Bx, point<int, 2>({3, -2}));
    EXPECT_DOUBLE_EQ(x[0], 0.3);
    EXPECT_DOUBLE_EQ(x[1], -0.3);
    EXPECT_DOUBLE_EQ(cell_center(L, point<int, 2>({3, -2}))[0], 0.35);
    EXPECT_DOUBLE_EQ(cell_volume(L), 0.02);
    EXPECT_DOUBLE_EQ(inverse_mesh_size(L)[1], 5.0);
}

TEST_F(PatchLayout2D, subLayout)
{
    auto const sub = sub_layout(L, box<int, 2>({7, 0}, {9, 3}));
    EXPECT_EQ(sub.cells, (box<int, 2>({7, 0}, {9, 3})));
    EXPECT_EQ(sub.level, 1);
    EXPECT_DOUBLE_EQ(sub.origin[0], 0.7);
    EXPECT_NEAR(sub.origin[1], 0.0, 1e-15);
    EXPECT_EQ(alloc_shape(sub, S::Bx), (std::array<std::uint32_t, 2>{8, 8}));
}

} // namespace plamn::core


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
