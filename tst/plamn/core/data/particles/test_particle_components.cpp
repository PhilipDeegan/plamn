// compared as sets: SoAChunked keeps the particles by cell

#include "plamn/core/data/particles/particle_components.hpp"
#include "plamn/core/data/particles/partitioning/particles_partitioning.hpp"
#include "plamn/core/data/particles/sorting/particles_sorting.hpp"

#include "tst/plamn/core/data/particles/test_particles.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <set>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core
{
template<std::size_t dim_, LayoutMode layout_>
struct Case
{
    auto static constexpr dim    = dim_;
    auto static constexpr layout = layout_;
};

template<typename C>
struct ParticleComponentsTest : public ::testing::Test
{
    using Particles_t = Particles<ParticlesOptions{C::dim, C::layout}>;
};

using Cases = ::testing::Types<Case<1, LayoutMode::AoS>, Case<2, LayoutMode::AoS>,
                               Case<3, LayoutMode::AoS>, Case<1, LayoutMode::AoSMapped>,
                               Case<2, LayoutMode::AoSMapped>, Case<3, LayoutMode::AoSMapped>,
                               Case<1, LayoutMode::SoA>, Case<2, LayoutMode::SoA>,
                               Case<3, LayoutMode::SoA>>; // SoAChunked: no iCell column
TYPED_TEST_SUITE(ParticleComponentsTest, Cases, );

namespace
{
    // add_particles, through AoSMapped for SoA (it has no emplace_back)
    template<typename Particles_t>
    void fill(Particles_t& particles, auto const& box, std::size_t const ppc)
    {
        if constexpr (Particles_t::layout_mode == LayoutMode::SoA)
        {
            Particles<ParticlesOptions{Particles_t::dimension, LayoutMode::AoSMapped}> staging;
            add_particles(staging, box, ppc);
            append_particles<ParticleType::Domain>(staging, particles);
        }
        else
            add_particles(particles, box, ppc);
    }

    // every particle of the views, as comparable tuples, sorted
    template<std::size_t dim>
    auto rows(auto const& c)
    {
        using Row = std::tuple<double, std::array<int, dim>, std::array<double, dim>,
                               std::array<double, 3>>;
        std::vector<Row> out(c.weight.size());
        for (std::size_t k = 0; k < out.size(); ++k)
        {
            auto& [w, cell, delta, v] = out[k];
            w                         = c.weight[k];
            for (std::size_t i = 0; i < dim; ++i)
            {
                cell[i]  = c.iCell[i][k];
                delta[i] = c.delta[i][k];
            }
            for (std::size_t i = 0; i < 3; ++i)
                v[i] = c.v[i][k];
        }
        std::sort(out.begin(), out.end());
        return out;
    }
} // namespace

TYPED_TEST(ParticleComponentsTest, readsAndWritesTheArraysOwnStorage)
{
    using Particles_t  = TestFixture::Particles_t;
    auto constexpr dim = TypeParam::dim;
    using Reference_t  = Particles<ParticlesOptions{dim, LayoutMode::AoS}>;

    damn::core::Box<int, dim> const box{mkn::kul::ConstArray<int, dim>(0),
                                        mkn::kul::ConstArray<int, dim>(3)};
    auto particles = [&] { // SoAChunked's offsets cover a box
        if constexpr (std::is_constructible_v<Particles_t, decltype(box)>)
            return Particles_t{box};
        else
            return Particles_t{};
    }();
    EXPECT_EQ(components(particles).weight.size(), 0u);
    fill(particles, box, 3);
    Reference_t reference;
    add_particles(reference, box, 3);
    ASSERT_GT(particles.size(), 0u);
    ASSERT_EQ(particles.size(), reference.size());

    auto const c = components(particles);
    ASSERT_EQ(c.weight.size(), particles.size());
    EXPECT_EQ(rows<dim>(c), rows<dim>(components(reference)));

    for (std::size_t k = 0; k < c.v[1].size(); ++k)
        c.v[1][k] = 42. + k;
    c.weight[0]            = -1.;
    Particles_t const copy = particles; // the writes are in the array's storage
    auto const cc          = components(copy);
    static_assert(std::is_const_v<std::remove_reference_t<decltype(cc.weight[0])>>);
    for (std::size_t k = 0; k < cc.v[1].size(); ++k)
        EXPECT_EQ(cc.v[1][k], 42. + k);
    EXPECT_EQ(cc.weight[0], -1.);

    std::size_t n = 0;
    cc.for_each([&](auto const& name, auto const& s) {
        EXPECT_FALSE(name.empty());
        EXPECT_EQ(s.size(), particles.size());
        ++n;
    });
    EXPECT_EQ(n, 1 + 2 * dim + 3);
}

// a particle copied out of a const SoA array's [] (the zip view: weight, iCell, delta, v)
TYPED_TEST(ParticleComponentsTest, constIndexingGivesAParticleToCopy)
{
    using Particles_t  = TestFixture::Particles_t;
    auto constexpr dim = TypeParam::dim;
    if constexpr (Particles_t::layout_mode != LayoutMode::SoA)
        GTEST_SKIP() << "SoA's const indexing";
    else
    {
        damn::core::Box<int, dim> const box{mkn::kul::ConstArray<int, dim>(0),
                                            mkn::kul::ConstArray<int, dim>(3)};
        Particles_t src, dst;
        fill(src, box, 3);
        ASSERT_GT(src.size(), 0u);
        auto const& from = src;
        for (std::size_t i = 0; i < from.size(); ++i)
            dst.push_back(from[i]);
        EXPECT_EQ(rows<dim>(components(dst)), rows<dim>(components(src)));

        // into itself: its columns grow while the view points into them
        auto const n = src.size();
        for (std::size_t i = 0; i < n; ++i)
            src.push_back(std::as_const(src)[i]);
        ASSERT_EQ(src.size(), 2 * n);
        auto const once = rows<dim>(components(dst));
        auto twice      = once;
        twice.insert(twice.end(), once.begin(), once.end());
        std::sort(twice.begin(), twice.end());
        EXPECT_EQ(rows<dim>(components(src)), twice);
    }
}

// SoA sorted (each cell's particles together, by delta within) and partitioned without an
//  iterator of its own: by index and its zip iterator
TYPED_TEST(ParticleComponentsTest, soaSortsAndPartitions)
{
    using Particles_t  = TestFixture::Particles_t;
    auto constexpr dim = TypeParam::dim;
    if constexpr (Particles_t::layout_mode != LayoutMode::SoA)
        GTEST_SKIP() << "SoA's sort and partition";
    else
    {
        using Box_t = damn::core::Box<int, dim>;
        Box_t const box{mkn::kul::ConstArray<int, dim>(0), mkn::kul::ConstArray<int, dim>(3)};
        Box_t const inner{mkn::kul::ConstArray<int, dim>(1), mkn::kul::ConstArray<int, dim>(2)};
        Particles_t ps;
        fill(ps, box, 3);
        auto const before = rows<dim>(components(ps));

        sort_particles(ps, box);
        EXPECT_EQ(rows<dim>(components(ps)), before); // the same particles
        std::set<std::array<int, dim>> done;
        for (std::size_t i = 0; i < ps.size(); ++i)
        {
            auto const cell = ps[i].iCell();
            if (i == 0 or cell != ps[i - 1].iCell())
                EXPECT_TRUE(done.insert(cell).second) << "a cell's particles apart";
            else
                EXPECT_LE(ps[i - 1].delta(), ps[i].delta());
        }

        std::size_t in = 0;
        for (auto const& row : before)
            in += isIn(damn::core::Point<int, dim>{std::get<1>(row)}, inner);
        auto const range = partition_particles(ps, inner);
        ASSERT_EQ(static_cast<std::size_t>(range.size()), in);
        for (std::size_t i = 0; i < in; ++i)
            EXPECT_TRUE(isIn(damn::core::Point<int, dim>{ps[i].iCell()}, inner));
        EXPECT_EQ(rows<dim>(components(ps)), before);
    }
}

} // namespace plamn::core


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
