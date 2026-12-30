// a model's sets on a level (models/level_storage.hpp over damn's level sets): hybrid's fields
//  laid out per centering, found by name, the particle arrays a store per particle type

#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn/plamn_core.hpp"

#include "plamn/models/hybrid/sets.hpp"
#include "plamn/models/level_storage.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "damn/amr/set_spec.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/memory/allocators.hpp"

#include "mkn/kul/span.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <type_traits>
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

    Layout_t layout(int const x0, int const y0, int const n)
    {
        return {damn::core::Box<int, 2>{{x0, y0}, {x0 + n - 1, y0 + n - 1}}, {.1, .1}, {}, 0};
    }

    hybrid::Set em()
    {
        return hybrid::Set{"em", damn::amr::OnRegrid::move}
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
    PartedSets sets{{em()}, core::LevelParticles<Particles>{pops}},
        apart{{em()}, core::LevelParticles<Particles>{pops}};
    sets.layout(std::vector{layout(0, 0, 10), layout(10, 0, 10), layout(0, 10, 10)});
    for (std::size_t slot = 0; slot < 3; ++slot)
        sets.store().make(slot, make(slot));

    // a view: where its arrays are, not their address, valid as the vectors grow
    core::PopulationParticles<Particles> const view{&sets.store(), 1, 1};
    auto const* data = view(ParticleArray::level_ghost_old).data();
    sets.free(2); // two smaller patches in its space: slots 2 and a new one
    auto const placed = sets.place(std::vector{layout(0, 0, 4), layout(0, 0, 4)});
    ASSERT_TRUE(placed);
    auto const slots = placed.value_or(std::vector<std::size_t>{});
    EXPECT_EQ(slots, (std::vector<std::size_t>{2, 3}));
    EXPECT_EQ(sets.store().slots(), 4u);
    EXPECT_FALSE(sets.store().made(2)); // made by its patch
    for (auto const slot : slots)
        sets.store().make(slot, make(slot));
    EXPECT_EQ(view(ParticleArray::level_ghost_old), (Particles{1, 3, 1}));
    EXPECT_EQ(view(ParticleArray::level_ghost_old).data(), data); // the particles did not move

    // a slot freed: its arrays gone
    sets.free(0);
    EXPECT_FALSE(sets.store().made(0));
    EXPECT_THROW(std::ignore = sets.store().at(ParticleArray::domain, 0, 0), std::runtime_error);

    // a patch taken in from sets apart brings its arrays
    apart.layout(std::vector{layout(0, 0, 8)});
    apart.store().make(0, make(7));
    EXPECT_EQ(sets.take(apart, {0}), std::vector<std::size_t>{0});
    EXPECT_EQ(sets.store().at(ParticleArray::patch_ghost, 0, 1), (Particles{7, 1, 1}));
    EXPECT_FALSE(apart.store().made(0));
}

TEST(LevelSets, a_species_arrays_each_of_its_own_type)
{
    // two species, ions and electrons: arrays of their own types and populations, slot for slot
    using Ions        = std::vector<int>;
    using Electrons   = std::vector<float>;
    using SpeciedSets = LevelSets<opts, Scalar, Ions, Electrons>;
    using core::ParticleArray;
    static_assert(SpeciedSets::n_stores == 2);
    static_assert(std::is_same_v<SpeciedSets::Store_t<1>, core::LevelParticles<Electrons>>);

    using IonStore      = core::LevelParticles<Ions>;
    using ElectronStore = core::LevelParticles<Electrons>;
    SpeciedSets sets{{em()}, IonStore{2}, ElectronStore{1}},
        apart{{em()}, IonStore{2}, ElectronStore{1}};
    sets.layout(std::vector{layout(0, 0, 10), layout(10, 0, 10)});
    auto const make = [](auto&& sets, std::size_t const slot) {
        sets.template store<0>().make(slot, [&](ParticleArray const array, std::size_t pop) {
            return Ions{static_cast<int>(slot), static_cast<int>(array), static_cast<int>(pop)};
        });
        sets.template store<1>().make(slot, [&](ParticleArray const, std::size_t) {
            return Electrons{static_cast<float>(slot) + .5f};
        });
    };
    for (std::size_t slot = 0; slot < 2; ++slot)
        make(sets, slot);
    EXPECT_EQ(sets.store<0>().at(ParticleArray::domain, 1, 1), (Ions{1, 0, 1}));
    EXPECT_EQ(sets.store<1>().at(ParticleArray::domain, 1, 0), (Electrons{1.5f}));

    // a slot freed and a patch taken in: every species' arrays
    sets.free(0);
    EXPECT_FALSE(sets.store<0>().made(0));
    EXPECT_FALSE(sets.store<1>().made(0));
    apart.layout(std::vector{layout(0, 0, 8)});
    make(apart, 0);
    EXPECT_EQ(sets.take(apart, {0}), std::vector<std::size_t>{0});
    EXPECT_EQ(sets.store<1>().at(ParticleArray::patch_ghost, 0, 0), (Electrons{.5f}));
    EXPECT_EQ(sets.store<0>().at(ParticleArray::patch_ghost, 0, 1), (Ions{0, 1, 1}));
    EXPECT_FALSE(apart.store<1>().made(0));
}

} // namespace plamn::models


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
