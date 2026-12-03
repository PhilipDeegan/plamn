// a set laid out on a level's patches, one allocation (models/level_arena.hpp)

#include "plamn/core/data/particles/level_particles.hpp"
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
#include <utility>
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
    EXPECT_LT(arena.size(), capacity);       // the regions as large as the smaller level's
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

namespace
{
    // every value of slot's slices set to (or checked against) a value of its own
    double value_of(std::size_t const slot, std::size_t const f, std::size_t const i)
    {
        return slot * 1e6 + f * 1e4 + i;
    }
    void fill(Arena& arena, std::size_t const slot, std::size_t const as)
    {
        for (std::size_t f = 0; f < arena.fields(); ++f)
        {
            auto const s = arena.slice(f, slot);
            for (std::size_t i = 0; i < s.size; ++i)
                s.data[i] = value_of(as, f, i);
        }
    }
    void expect_values(Arena& arena, std::size_t const slot, std::size_t const as)
    {
        for (std::size_t f = 0; f < arena.fields(); ++f)
        {
            auto const s = arena.slice(f, slot);
            for (std::size_t i = 0; i < s.size; ++i)
                ASSERT_EQ(s.data[i], value_of(as, f, i)) << slot << " " << f << " " << i;
        }
    }
    // no two live slots' slices of a field overlap, each within its region, aligned
    void expect_apart(Arena& arena, std::size_t const slots)
    {
        for (std::size_t f = 0; f < arena.fields(); ++f)
            for (std::size_t a = 0; a < slots; ++a)
            {
                if (!arena.live(a))
                    continue;
                auto const sa     = arena.slice(f, a);
                auto const region = arena.region(f);
                EXPECT_GE(sa.data, region.data);
                EXPECT_LE(sa.data + sa.size, region.data + region.size);
                EXPECT_EQ(reinterpret_cast<std::uintptr_t>(sa.data)
                              % (Arena::align * sizeof(double)),
                          0u);
                for (std::size_t b = a + 1; b < slots; ++b)
                    if (arena.live(b))
                    {
                        auto const sb = arena.slice(f, b);
                        EXPECT_TRUE(sa.data + sa.size <= sb.data or sb.data + sb.size <= sa.data)
                            << f << ": " << a << " " << b;
                    }
            }
    }
    std::vector<std::size_t> sizes_of(Layout_t const& l)
    {
        std::vector<std::size_t> sizes;
        for (auto const& field : em().fields)
            sizes.push_back(mkn::kul::math::product(alloc_shape(l, field.qty), std::size_t{1}));
        return sizes;
    }
} // namespace

TEST(LevelArena, a_freed_slot_s_space_is_placed_into_the_others_staying)
{
    Arena arena;
    std::vector const layouts{layout(0, 0, 10), layout(10, 0, 10), layout(0, 10, 10)};
    arena.layout(em(), layouts);
    for (std::size_t p = 0; p < 3; ++p)
        fill(arena, p, p);
    auto const* middle = arena.slice(0, 1).data;
    auto const* last   = arena.slice(0, 2).data;

    arena.free(1);
    EXPECT_FALSE(arena.place(3, sizes_of(layout(0, 0, 40)))); // nowhere large enough
    EXPECT_FALSE(arena.live(3));
    ASSERT_TRUE(arena.place(3, sizes_of(layout(0, 0, 8)))); // the freed slot's space
    EXPECT_EQ(arena.slice(0, 3).data, middle);
    EXPECT_EQ(arena.slice(0, 2).data, last);
    expect_values(arena, 0, 0);
    expect_values(arena, 2, 2);
    expect_apart(arena, 4);
}

TEST(LevelArena, packed_in_place_when_the_live_fit_grown_else_the_values_moved)
{
    Arena arena;
    std::vector const layouts{layout(0, 0, 10), layout(10, 0, 10), layout(0, 10, 10)};
    arena.layout(em(), layouts);
    for (std::size_t p = 0; p < 3; ++p)
        fill(arena, p, p);
    auto const capacity = arena.capacity();
    auto const* memory  = arena.region(0).data;

    // the first freed: 2 packed down, an incoming as large as the freed after it, in place
    Arena other;
    other.layout(em(), std::vector{layout(0, 0, 10), layout(0, 0, 12)});
    fill(other, 0, 7);
    fill(other, 1, 8);
    auto const incoming = [&](std::size_t const slot, std::size_t const from) {
        Arena::Incoming in{slot, {}, {}};
        for (std::size_t f = 0; f < other.fields(); ++f)
        {
            in.from.push_back(other.slice(f, from));
            in.sizes.push_back(in.from.back().size);
        }
        return in;
    };
    arena.free(0);
    arena.pack({incoming(3, 0)});
    EXPECT_EQ(arena.capacity(), capacity);
    EXPECT_EQ(arena.region(0).data, memory);
    EXPECT_EQ(arena.slice(0, 1).data, memory); // packed down
    expect_values(arena, 1, 1);
    expect_values(arena, 2, 2);
    expect_values(arena, 3, 7);
    expect_apart(arena, 4);

    // more than the capacity: grown, every value with it
    arena.pack({incoming(4, 1)});
    EXPECT_GT(arena.capacity(), capacity);
    expect_values(arena, 1, 1);
    expect_values(arena, 2, 2);
    expect_values(arena, 3, 7);
    expect_values(arena, 4, 8);
    expect_apart(arena, 5);
}

TEST(LevelSets, a_regrid_s_patches_taken_in_from_sets_apart)
{
    using Sets = LevelSets<damn::AllocatorMode::CPU, core::HybridQuantity::Scalar>;
    Sets sets{{em()}}, apart{{em()}};
    sets.layout(std::vector{layout(0, 0, 10), layout(10, 0, 10), layout(0, 10, 10)});
    for (std::size_t p = 0; p < 3; ++p)
        fill(sets.arena(0), p, p);
    auto const* memory = sets.arena(0).region(0).data;

    // a smaller patch in the space of one gone: no move of the others
    apart.layout(std::vector{layout(0, 0, 9)});
    fill(apart.arena(0), 0, 5);
    sets.free(1);
    EXPECT_EQ(sets.take(apart, {0}), std::vector<std::size_t>{1}); // the slot freed
    EXPECT_EQ(sets.arena(0).region(0).data, memory);
    expect_values(sets.arena(0), 0, 0);
    expect_values(sets.arena(0), 1, 5);
    expect_values(sets.arena(0), 2, 2);

    // two more than fit: everything packed in memory grown to fit
    apart.layout(std::vector{layout(0, 0, 10), layout(0, 0, 14)});
    fill(apart.arena(0), 0, 6);
    fill(apart.arena(0), 1, 7);
    EXPECT_EQ(sets.take(apart, {0, 1}), (std::vector<std::size_t>{3, 4}));
    EXPECT_NE(sets.arena(0).region(0).data, memory);
    for (auto const& [slot, as] : {std::pair{0, 0}, {1, 5}, {2, 2}, {3, 6}, {4, 7}})
        expect_values(sets.arena(0), slot, as);
    expect_apart(sets.arena(0), 5);

    // every new patch fits the free space or none is placed
    sets.free(0);
    EXPECT_FALSE(
        sets.place(std::vector{layout(0, 0, 10), layout(0, 0, 10)}, [](auto const& l, auto q) {
            return mkn::kul::math::product(alloc_shape(l, q), std::size_t{1});
        }));
    EXPECT_FALSE(sets.used(0));
    EXPECT_FALSE(sets.arena(0).live(0));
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

TEST(LevelSets, a_level_s_particle_arrays_slot_for_slot)
{
    // the level holds the arrays whatever they are: a vector of ints stands for a particle array
    using Particles = std::vector<int>;
    using Sets      = LevelSets<damn::AllocatorMode::CPU, core::HybridQuantity::Scalar, Particles>;
    using core::ParticleArray;
    auto const values = [](auto const& l, auto q) {
        return mkn::kul::math::product(alloc_shape(l, q), std::size_t{1});
    };
    auto const make = [](std::size_t const slot) {
        return [slot](ParticleArray const array, std::size_t const pop) {
            return Particles{static_cast<int>(slot), static_cast<int>(array),
                             static_cast<int>(pop)};
        };
    };

    std::size_t constexpr pops = 2;
    Sets sets{{em()}, pops}, apart{{em()}, pops};
    sets.layout(std::vector{layout(0, 0, 10), layout(10, 0, 10), layout(0, 10, 10)});
    for (std::size_t slot = 0; slot < 3; ++slot)
        sets.particles().make(slot, make(slot));

    // a view: where its arrays are, not their address, valid as the vectors grow
    core::PopulationParticles<Particles> const view{&sets.particles(), 1, 1};
    auto const* data = view(ParticleArray::level_ghost_old).data();
    sets.free(2); // two smaller patches in its space: slots 2 and a new one
    auto const placed = sets.place(std::vector{layout(0, 0, 4), layout(0, 0, 4)}, values);
    ASSERT_TRUE(placed);
    auto const slots = placed.value_or(std::vector<std::size_t>{});
    EXPECT_EQ(slots, (std::vector<std::size_t>{2, 3}));
    EXPECT_EQ(sets.particles().slots(), 4u);
    EXPECT_FALSE(sets.particles().made(2)); // made by its patch
    for (auto const slot : slots)
        sets.particles().make(slot, make(slot));
    EXPECT_EQ(view(ParticleArray::level_ghost_old), (Particles{1, 3, 1}));
    EXPECT_EQ(view(ParticleArray::level_ghost_old).data(), data); // the particles did not move

    // a slot freed: its arrays gone
    sets.free(0);
    EXPECT_FALSE(sets.particles().made(0));
    EXPECT_THROW(std::ignore = sets.particles().at(ParticleArray::domain, 0, 0),
                 std::runtime_error);

    // a patch taken in from sets apart brings its arrays
    apart.layout(std::vector{layout(0, 0, 8)});
    apart.particles().make(0, make(7));
    EXPECT_EQ(sets.take(apart, {0}), std::vector<std::size_t>{0});
    EXPECT_EQ(sets.particles().at(ParticleArray::patch_ghost, 0, 1), (Particles{7, 1, 1}));
    EXPECT_FALSE(apart.particles().made(0));
}

} // namespace plamn::models


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
