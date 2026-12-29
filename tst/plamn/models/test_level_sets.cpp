// a model's sets on a level: every field's region laid out alike, a patch's start per centering
//  (models/level_sets.hpp), each set one allocation (models/level_arena.hpp)

#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn/plamn_core.hpp"

#include "plamn/models/hybrid/sets.hpp"
#include "plamn/models/level_arena.hpp"
#include "plamn/models/level_sets.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "damn/core/data/tiles/tile_padding.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/memory/allocators.hpp"

#include "mkn/kul/span.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::models
{
namespace
{
    auto constexpr opts = SimOpts{2, 1};
    using Layout_t      = core::PLAMN_Types<opts>::Hybrid::Layout_t;
    using Scalar        = core::HybridQuantity::Scalar;
    using Sets          = LevelSets<opts, Scalar>;
    using Arena         = Sets::Arena;

    template<typename Layout = Layout_t>
    Layout layout(int const x0, int const y0, int const n)
    {
        return {damn::core::Box<int, 2>{{x0, y0}, {x0 + n - 1, y0 + n - 1}}, {.1, .1}, {}, 0};
    }

    hybrid::Set em()
    {
        return hybrid::Set{"em", OnRegrid::move}
            .vector("EM_B", core::HybridQuantity::B())
            .vector("EM_E", core::HybridQuantity::E());
    }

    std::size_t values(Layout_t const& l, Scalar const qty)
    {
        return mkn::kul::math::product(alloc_shape(l, qty), std::size_t{1});
    }

    bool aligned(double const* p)
    {
        return reinterpret_cast<std::uintptr_t>(p) % (Arena::align * sizeof(double)) == 0;
    }

    // every live slot's slice of every field: as large as the field on its patch, at its
    //  centering's start in the field's region, aligned, within the region, apart from the others
    template<typename S>
    void expect_laid_out(S& sets, std::vector<std::size_t> const& slots, auto const& layout_of)
    {
        for (auto const& set : sets.specs())
            for (auto const& field : set.fields)
            {
                auto const region = sets.region(field.name);
                auto const c      = core::centering<2>(field.qty);
                for (auto const a : slots)
                {
                    auto const s = sets.slice(field.name, a);
                    EXPECT_EQ(s.size, values(layout_of(a), field.qty)) << field.name << " " << a;
                    EXPECT_EQ(s.data, region.data + sets.layout(c).offset(0, sets.node(a, c)));
                    EXPECT_TRUE(aligned(s.data));
                    EXPECT_LE(s.data + s.size, region.data + region.size);
                    for (auto const b : slots)
                        if (b != a)
                        {
                            auto const o = sets.slice(field.name, b);
                            EXPECT_TRUE(s.data + s.size <= o.data or o.data + o.size <= s.data)
                                << field.name << ": " << a << " " << b;
                        }
                }
            }
    }
    void expect_laid_out(Sets& sets, std::vector<Layout_t> const& layouts)
    {
        std::vector<std::size_t> slots;
        for (std::size_t p = 0; p < layouts.size(); ++p)
            slots.push_back(p);
        expect_laid_out(sets, slots, [&](auto const p) { return layouts[p]; });
    }

    // every value of slot's slices set to (or checked against) a value of its own
    double value_of(std::size_t const slot, std::size_t const f, std::size_t const i)
    {
        return slot * 1e6 + f * 1e4 + i;
    }
    void fill(Sets& sets, std::size_t const slot, std::size_t const as)
    {
        for (std::size_t f = 0; auto const& field : sets.specs()[0].fields)
        {
            auto const s = sets.slice(field.name, slot);
            for (std::size_t i = 0; i < s.size; ++i)
                s.data[i] = value_of(as, f, i);
            ++f;
        }
    }
    void expect_values(Sets& sets, std::size_t const slot, std::size_t const as)
    {
        for (std::size_t f = 0; auto const& field : sets.specs()[0].fields)
        {
            auto const s = sets.slice(field.name, slot);
            for (std::size_t i = 0; i < s.size; ++i)
                ASSERT_EQ(s.data[i], value_of(as, f, i)) << slot << " " << f << " " << i;
            ++f;
        }
    }
} // namespace

TEST(LevelSets, a_patch_starts_alike_in_every_field_of_a_centering)
{
    static_assert(std::is_same_v<Sets::Spans, mkn::kul::NestedSpanSet<double, 1>>); // untiled
    Sets sets{hybrid::sets({"protons", "alpha"}, core::hybrid::IsothermalClosure{})};
    std::vector const layouts{layout(0, 0, 10), layout(10, 0, 7), layout(0, 10, 13)};
    sets.layout(layouts);
    EXPECT_GT(sets.capacity(), 0u);
    expect_laid_out(sets, layouts);

    // fields of a centering (in 2D: Bx and Ey, Ez and a density, Ex and Jx): their slices the
    //  same distance into their regions, whatever the set
    for (std::size_t p = 0; p < layouts.size(); ++p)
    {
        auto const at = [&](std::string const& name) {
            return sets.slice(name, p).data - sets.region(name).data;
        };
        EXPECT_EQ(at("EM_B_x"), at("EM_E_y"));
        EXPECT_EQ(at("EM_E_z"), at("protons_density"));
        EXPECT_EQ(at("EM_E_x"), at("J_x"));
    }
}

TEST(LevelSets, a_smaller_level_fits_without_growing)
{
    Sets sets{{em()}};
    sets.layout(std::vector{layout(0, 0, 16), layout(16, 0, 16)});
    auto const capacity = sets.capacity();
    auto const* memory  = sets.region("EM_B_x").data;

    std::vector const smaller{layout(0, 0, 8), layout(8, 0, 8), layout(0, 8, 8)};
    sets.layout(smaller);
    EXPECT_EQ(sets.capacity(), capacity);
    EXPECT_LT(sets.size(), capacity);              // as large as the smaller level's
    EXPECT_EQ(sets.region("EM_B_x").data, memory); // the same memory: nothing allocated
    EXPECT_THROW(std::ignore = sets.arena(0).previous(0), std::runtime_error);
    expect_laid_out(sets, smaller);
}

TEST(LevelSets, a_larger_level_grows_keeping_the_old_memory_until_released)
{
    Sets sets{{em()}};
    sets.layout(std::vector{layout(0, 0, 8)});
    auto const* old               = sets.region("EM_B_x").data;
    sets.region("EM_B_x").data[0] = 42; // a value a regrid would move

    std::vector const larger{layout(0, 0, 16), layout(16, 0, 16)};
    sets.layout(larger);
    EXPECT_EQ(sets.arena(0).previous(0).data, old); // still there for the regrid's moves
    EXPECT_EQ(sets.arena(0).previous(0).data[0], 42);
    expect_laid_out(sets, larger);
    sets.release_previous();
    EXPECT_THROW(std::ignore = sets.arena(0).previous(0), std::runtime_error);
}

TEST(LevelSets, a_freed_slot_s_space_is_placed_into_the_others_staying)
{
    Sets sets{{em()}};
    sets.layout(std::vector{layout(0, 0, 10), layout(10, 0, 10), layout(0, 10, 10)});
    for (std::size_t p = 0; p < 3; ++p)
        fill(sets, p, p);
    auto const* middle = sets.slice("EM_B_x", 1).data;
    auto const* last   = sets.slice("EM_B_x", 2).data;

    sets.free(1);
    EXPECT_FALSE(sets.place(std::vector{layout(0, 0, 40)})); // nowhere large enough
    EXPECT_FALSE(sets.used(1));
    auto const placed = sets.place(std::vector{layout(0, 0, 8)}); // the freed slot's space
    ASSERT_TRUE(placed);
    EXPECT_EQ(*placed, std::vector<std::size_t>{1});
    EXPECT_EQ(sets.slice("EM_B_x", 1).data, middle);
    EXPECT_EQ(sets.slice("EM_B_x", 2).data, last);
    expect_values(sets, 0, 0);
    expect_values(sets, 2, 2);
    std::vector const layouts{layout(0, 0, 10), layout(0, 0, 8), layout(0, 10, 10)};
    expect_laid_out(sets, {0, 1, 2}, [&](auto const p) { return layouts[p]; });

    // every new patch fits the free space or none is placed
    sets.free(0);
    EXPECT_FALSE(sets.place(std::vector{layout(0, 0, 10), layout(0, 0, 10)}));
    EXPECT_FALSE(sets.used(0));
    EXPECT_FALSE(sets.used(3));
}

TEST(LevelSets, a_freed_slot_s_padding_is_free_space_too)
{
    // a patch larger than the freed one, within its aligned size: it fits the freed node and the
    //  padding before the next node. One field: one centering to fit (with every centering of
    //  E and B no box falls in all their paddings at once)
    auto const freed = layout(10, 0, 10);
    auto const aligned
        = [](std::size_t const n) { return (n + Arena::align - 1) / Arena::align * Arena::align; };
    auto const size = values(freed, Scalar::Bz);
    std::optional<Layout_t> larger;
    for (int nx = 1; nx <= 40 and !larger; ++nx)
        for (int ny = 1; ny <= 40 and !larger; ++ny)
        {
            Layout_t const l{damn::core::Box<int, 2>{{0, 0}, {nx - 1, ny - 1}}, {.1, .1}, {}, 0};
            if (auto const n = values(l, Scalar::Bz); n > size and n <= aligned(size))
                larger = l;
        }
    if (!larger) // unaligned builds (Arena::align 1): no padding
        GTEST_SKIP() << "no patch between the freed one's size and its aligned size";

    Sets sets{{hybrid::Set{"bz", OnRegrid::move}.scalar("Bz", Scalar::Bz)}};
    sets.layout(std::vector{layout(0, 0, 10), freed, layout(0, 10, 10)});
    auto const* middle = sets.slice("Bz", 1).data;
    auto const* last   = sets.slice("Bz", 2).data;
    sets.free(1);
    auto const placed = sets.place(std::vector{*larger});
    ASSERT_TRUE(placed);
    EXPECT_EQ(*placed, std::vector<std::size_t>{1});
    EXPECT_EQ(sets.slice("Bz", 1).data, middle);
    EXPECT_EQ(sets.slice("Bz", 2).data, last);
}

TEST(LevelSets, a_regrid_s_patches_taken_in_from_sets_apart)
{
    Sets sets{{em()}}, apart{{em()}};
    sets.layout(std::vector{layout(0, 0, 10), layout(10, 0, 10), layout(0, 10, 10)});
    for (std::size_t p = 0; p < 3; ++p)
        fill(sets, p, p);
    auto const* memory = sets.region("EM_B_x").data;

    // a smaller patch in the space of one gone: no move of the others
    apart.layout(std::vector{layout(0, 0, 9)});
    fill(apart, 0, 5);
    sets.free(1);
    EXPECT_EQ(sets.take(apart, {0}), std::vector<std::size_t>{1}); // the slot freed
    EXPECT_EQ(sets.region("EM_B_x").data, memory);
    expect_values(sets, 0, 0);
    expect_values(sets, 1, 5);
    expect_values(sets, 2, 2);

    // two more than fit: everything packed in memory grown to fit
    apart.layout(std::vector{layout(0, 0, 10), layout(0, 0, 14)});
    fill(apart, 0, 6);
    fill(apart, 1, 7);
    EXPECT_EQ(sets.take(apart, {0, 1}), (std::vector<std::size_t>{3, 4}));
    EXPECT_NE(sets.region("EM_B_x").data, memory);
    for (auto const& [slot, as] : {std::pair{0, 0}, {1, 5}, {2, 2}, {3, 6}, {4, 7}})
        expect_values(sets, slot, as);
    std::vector const layouts{layout(0, 0, 10), layout(0, 0, 9), layout(0, 10, 10),
                              layout(0, 0, 10), layout(0, 0, 14)};
    expect_laid_out(sets, {0, 1, 2, 3, 4}, [&](auto const p) { return layouts[p]; });
}

TEST(LevelSets, packed_in_place_when_the_live_fit)
{
    Sets sets{{em()}}, apart{{em()}};
    sets.layout(
        std::vector{layout(0, 0, 10), layout(10, 0, 10), layout(0, 10, 10), layout(10, 10, 10)});
    for (std::size_t p = 0; p < 4; ++p)
        fill(sets, p, p);
    auto const capacity = sets.capacity();
    auto const* memory  = sets.region("EM_B_x").data;

    // two freed apart, an incoming larger than either's space: 1 and 3 packed down, the
    //  incoming after them, in the same memory
    apart.layout(std::vector{layout(0, 0, 12)});
    fill(apart, 0, 7);
    sets.free(0);
    sets.free(2);
    EXPECT_EQ(sets.take(apart, {0}), std::vector<std::size_t>{0});
    EXPECT_EQ(sets.capacity(), capacity);
    EXPECT_EQ(sets.region("EM_B_x").data, memory);
    EXPECT_EQ(sets.slice("EM_B_x", 1).data, memory); // packed down
    expect_values(sets, 0, 7);
    expect_values(sets, 1, 1);
    expect_values(sets, 3, 3);
    std::vector const layouts{layout(0, 0, 12), layout(0, 0, 10), {}, layout(0, 0, 10)};
    expect_laid_out(sets, {0, 1, 3}, [&](auto const p) { return layouts[p]; });
}

TEST(LevelSets, a_model_s_sets_by_field_name)
{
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
            EXPECT_EQ(sets.slice(name, p).size, values(layouts[p], spec.qty));
    }
    EXPECT_FALSE(sets.has("EM_B0_x"));
    EXPECT_THROW(std::ignore = sets.where("nothing"), std::runtime_error);
    // a field in two sets is refused
    EXPECT_THROW((Sets{{em(), em()}}), std::runtime_error);
}

TEST(LevelSets, tiled_each_tile_a_span_of_its_patch_s)
{
    auto constexpr tiled
        = SimOpts{.dimension = 2, .interp_order = 1, .layout_mode = core::LayoutMode::AoSCMTS};
    using TiledSets = LevelSets<tiled, Scalar>;
    using Grid_t    = core::PLAMN_Types<tiled>::Hybrid::Grid_t;
    static_assert(std::is_same_v<TiledSets::Spans, mkn::kul::NestedSpanSet<double, 2>>);

    TiledSets sets{{em()}};
    using TiledLayout = core::PLAMN_Types<tiled>::Hybrid::Layout_t;
    std::vector const layouts{layout<TiledLayout>(0, 0, 25), layout<TiledLayout>(25, 0, 16)};
    sets.layout(layouts);
    for (std::size_t p = 0; p < layouts.size(); ++p)
    {
        ASSERT_GT(sets.tiles(p).size(), 1u);
        for (auto const& field : em().fields)
        {
            auto const c      = core::centering<2>(field.qty);
            auto const region = sets.region(field.name);
            auto const slice  = sets.slice(field.name, p);
            EXPECT_EQ(slice.size, Grid_t::values(layouts[p], field.qty)); // its tile set's
            // each tile its values (ghosts, primal nodes), aligned, after the one before, the
            //  first where the patch starts
            auto const spans = sets.spans(field.name);
            auto const node  = sets.node(p, c);
            EXPECT_EQ(spans.at(node, 0).data(), slice.data);
            double const* end = slice.data;
            for (std::size_t t = 0; t < sets.tiles(p).size(); ++t)
            {
                auto const tile = spans.at(node, t);
                EXPECT_EQ(tile.size(),
                          damn::core::tile_shape(sets.tiles(p)[t], c, TiledLayout::ghost_width,
                                                 damn::core::TilePadding{})
                              .values());
                EXPECT_TRUE(aligned(tile.data()));
                EXPECT_GE(tile.data(), end);
                end = tile.data() + tile.size();
                EXPECT_LE(end, slice.data + slice.size);
            }
            EXPECT_GE(slice.data, region.data);
        }
    }
}

TEST(LevelSets, a_level_s_particle_arrays_slot_for_slot)
{
    // the level holds the arrays whatever they are: a vector of ints stands for a particle array
    using Particles  = std::vector<int>;
    using PartedSets = LevelSets<opts, Scalar, Particles>;
    using core::ParticleArray;
    auto const make = [](std::size_t const slot) {
        return [slot](ParticleArray const array, std::size_t const pop) {
            return Particles{static_cast<int>(slot), static_cast<int>(array),
                             static_cast<int>(pop)};
        };
    };

    std::size_t constexpr pops = 2;
    PartedSets sets{{em()}, {pops}}, apart{{em()}, {pops}};
    sets.layout(std::vector{layout(0, 0, 10), layout(10, 0, 10), layout(0, 10, 10)});
    for (std::size_t slot = 0; slot < 3; ++slot)
        sets.particles().make(slot, make(slot));

    // a view: where its arrays are, not their address, valid as the vectors grow
    core::PopulationParticles<Particles> const view{&sets.particles(), 1, 1};
    auto const* data = view(ParticleArray::level_ghost_old).data();
    sets.free(2); // two smaller patches in its space: slots 2 and a new one
    auto const placed = sets.place(std::vector{layout(0, 0, 4), layout(0, 0, 4)});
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

TEST(LevelSets, a_species_arrays_each_of_its_own_type)
{
    // two species, ions and electrons: arrays of their own types and populations, slot for slot
    using Ions        = std::vector<int>;
    using Electrons   = std::vector<float>;
    using SpeciedSets = LevelSets<opts, Scalar, Ions, Electrons>;
    using core::ParticleArray;
    static_assert(SpeciedSets::n_species == 2);
    static_assert(std::is_same_v<SpeciedSets::Particles_t<1>, core::LevelParticles<Electrons>>);

    SpeciedSets sets{{em()}, {2, 1}}, apart{{em()}, {2, 1}};
    sets.layout(std::vector{layout(0, 0, 10), layout(10, 0, 10)});
    auto const make = [](auto&& sets, std::size_t const slot) {
        sets.template particles<0>().make(slot, [&](ParticleArray const array, std::size_t pop) {
            return Ions{static_cast<int>(slot), static_cast<int>(array), static_cast<int>(pop)};
        });
        sets.template particles<1>().make(slot, [&](ParticleArray const, std::size_t) {
            return Electrons{static_cast<float>(slot) + .5f};
        });
    };
    for (std::size_t slot = 0; slot < 2; ++slot)
        make(sets, slot);
    EXPECT_EQ(sets.particles<0>().at(ParticleArray::domain, 1, 1), (Ions{1, 0, 1}));
    EXPECT_EQ(sets.particles<1>().at(ParticleArray::domain, 1, 0), (Electrons{1.5f}));

    std::size_t n_species = 0;
    sets.for_each_species([&](auto const s, auto& species) {
        EXPECT_EQ(s(), n_species++);
        EXPECT_EQ(species.slots(), 2u);
    });
    EXPECT_EQ(n_species, 2u);

    // a slot freed and a patch taken in: every species' arrays
    sets.free(0);
    EXPECT_FALSE(sets.particles<0>().made(0));
    EXPECT_FALSE(sets.particles<1>().made(0));
    apart.layout(std::vector{layout(0, 0, 8)});
    make(apart, 0);
    EXPECT_EQ(sets.take(apart, {0}), std::vector<std::size_t>{0});
    EXPECT_EQ(sets.particles<1>().at(ParticleArray::patch_ghost, 0, 0), (Electrons{.5f}));
    EXPECT_EQ(sets.particles<0>().at(ParticleArray::patch_ghost, 0, 1), (Ions{0, 1, 1}));
    EXPECT_FALSE(apart.particles<1>().made(0));
}

} // namespace plamn::models


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
