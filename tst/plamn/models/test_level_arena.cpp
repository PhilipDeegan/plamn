// a set laid out on a level's patches, one allocation (models/level_arena.hpp)

#include "plamn/plamn_core.hpp"

#include "plamn/models/hybrid/sets.hpp"
#include "plamn/models/level_arena.hpp"
#include "plamn/models/level_sets.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "damn/core/geometry/box.hpp"
#include "damn/core/memory/allocators.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace plamn::models
{
namespace
{
    using Layout_t = core::PLAMN_Types<SimOpts{2, 1}>::Hybrid::Layout_t;
    using Arena    = LevelArena<damn::AllocatorMode::CPU>;

    Layout_t layout(int const x0, int const y0, int const n)
    {
        return {damn::core::Box<int, 2>{{x0, y0}, {x0 + n - 1, y0 + n - 1}}, {.1, .1}, {}, 0};
    }

    hybrid::Set em()
    {
        return hybrid::Set{"em", OnRegrid::move}
            .vector("EM_B", core::HybridQuantity::B())
            .vector("EM_E", core::HybridQuantity::E());
    }

    // every slice within its field's region, aligned, as large as its field on its patch, the
    //  slices of a region apart
    void check(Arena& arena, hybrid::Set const& set, std::vector<Layout_t> const& layouts)
    {
        for (std::size_t f = 0; f < arena.fields(); ++f)
        {
            auto const region = arena.region(f);
            double const* end = region.data;
            for (std::size_t p = 0; p < arena.patches(); ++p)
            {
                auto const s = arena.slice(f, p);
                auto const n = mkn::kul::math::product(alloc_shape(layouts[p], set.fields[f].qty),
                                                       std::size_t{1});
                EXPECT_EQ(s.size, n);
                EXPECT_EQ(
                    reinterpret_cast<std::uintptr_t>(s.data) % (Arena::align * sizeof(double)), 0u);
                EXPECT_GE(s.data, end); // after the previous slice
                end = s.data + s.size;
                EXPECT_LE(end, region.data + region.size);
            }
        }
    }
} // namespace

TEST(LevelArena, slices_of_every_field_on_every_patch)
{
    Arena arena;
    std::vector const layouts{layout(0, 0, 10), layout(10, 0, 7), layout(0, 10, 13)};
    EXPECT_TRUE(arena.layout(em(), layouts));
    EXPECT_EQ(arena.fields(), 6u);
    EXPECT_EQ(arena.patches(), 3u);
    check(arena, em(), layouts);
}

TEST(LevelArena, a_smaller_level_fits_without_growing)
{
    Arena arena;
    EXPECT_TRUE(arena.layout(em(), std::vector{layout(0, 0, 16), layout(16, 0, 16)}));
    auto const capacity = arena.capacity();
    auto const* memory  = arena.region(0).data;

    std::vector const smaller{layout(0, 0, 8), layout(8, 0, 8), layout(0, 8, 8)};
    EXPECT_FALSE(arena.layout(em(), smaller));
    EXPECT_EQ(arena.capacity(), capacity);
    EXPECT_EQ(arena.region(0).data, memory); // the same memory: nothing allocated
    check(arena, em(), smaller);
    EXPECT_THROW(std::ignore = arena.previous(0), std::runtime_error);
}

TEST(LevelArena, a_larger_level_grows_keeping_the_old_memory_until_released)
{
    Arena arena;
    EXPECT_TRUE(arena.layout(em(), std::vector{layout(0, 0, 8)}));
    auto const* old         = arena.region(0).data;
    arena.region(0).data[0] = 42; // a value a regrid would move

    std::vector const larger{layout(0, 0, 16), layout(16, 0, 16)};
    EXPECT_TRUE(arena.layout(em(), larger));
    EXPECT_GT(arena.capacity(), 0u);
    EXPECT_EQ(arena.previous(0).data, old); // still there for the regrid's moves
    EXPECT_EQ(arena.previous(0).data[0], 42);
    check(arena, em(), larger);
    arena.release_previous();
    EXPECT_THROW(std::ignore = arena.previous(0), std::runtime_error);
}

TEST(LevelSets, a_model_s_sets_by_field_name)
{
    using Sets = LevelSets<damn::AllocatorMode::CPU, core::HybridQuantity::Scalar>;
    Sets sets{hybrid::sets({"protons", "alpha"}, core::hybrid::IsothermalClosure{})};
    std::vector const layouts{layout(0, 0, 10), layout(10, 0, 10)};
    sets.layout(layouts);

    for (auto const* name : {"EM_B_x", "EM_E_z", "J_y", "protons_flux_x", "alpha_density", "Pe"})
    {
        ASSERT_TRUE(sets.has(name)) << name;
        auto const w     = sets.where(name);
        auto const& spec = sets.specs()[w.set].fields[w.field];
        EXPECT_EQ(spec.name, name);
        for (std::size_t p = 0; p < layouts.size(); ++p)
        {
            auto const s = sets.slice(name, p);
            EXPECT_EQ(s.size,
                      mkn::kul::math::product(alloc_shape(layouts[p], spec.qty), std::size_t{1}));
        }
    }
    EXPECT_FALSE(sets.has("EM_B0_x"));
    EXPECT_THROW(std::ignore = sets.where("nothing"), std::runtime_error);
    // a field in two sets is refused
    EXPECT_THROW((Sets{{em(), em()}}), std::runtime_error);
}

} // namespace plamn::models


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
