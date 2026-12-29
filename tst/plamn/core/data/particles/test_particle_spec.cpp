// ParticleSpec: the encodings / byte counts accepted, the defaults giving today's types, and SoA
//  storage of other encodings (chunked SoA layouts): a particle in and out, its components encoded
//  as the spec says

#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particle_iteration.hpp"
#include "plamn/core/data/particles/particle_spec.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/plamn_core.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/core/data/grid/test_layout_fixtures.hpp"

#include "damn/core/geometry/box.hpp"

#include "mkn/kul/precision.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <type_traits>

namespace plamn::core
{

static_assert(ParticleSpec{}.is_default() and ParticleSpec{}.valid());
static_assert(SimOpts{}.species == SpeciesSpecs{});

// the defaults: the ions' and electrons' particles are the particles of before
template<std::size_t dim, LayoutMode layout_mode>
bool constexpr default_types()
{
    using Hybrid = PLAMN_Types<SimOpts{.dimension = dim, .layout_mode = layout_mode}>::Hybrid;
    using Before = Particles<ParticlesOptions{dim, layout_mode, StorageMode::VECTOR}>;
    return std::is_same_v<typename Hybrid::Particles_t, Before>
           and std::is_same_v<typename Hybrid::IonParticles_t, Before>
           and std::is_same_v<typename Hybrid::ElectronParticles_t, Before>;
}

template<LayoutMode layout_mode>
bool constexpr default_types_all_dims()
{
    return default_types<1, layout_mode>() and default_types<2, layout_mode>()
           and default_types<3, layout_mode>();
}

static_assert(default_types_all_dims<LayoutMode::AoS>());
static_assert(default_types_all_dims<LayoutMode::AoSMapped>());
static_assert(default_types_all_dims<LayoutMode::SoA>());
static_assert(default_types_all_dims<LayoutMode::SoAChunked>());

// a spec reaches the SoA storage, and the views made from it (the storage alone: Particles takes
//  only the default so far)
template<LayoutMode layout_mode>
bool constexpr storage_has_spec()
{
    auto constexpr spec = ParticleSpec{{Encoding::FixedPoint, 4}, {Encoding::Float, 4}};
    static_assert(spec.valid() and !spec.is_default());
    auto constexpr opts = ParticlesOptions{.dim = 2, .layout_mode = layout_mode, .particle = spec};
    using Storage       = ParticlesResolver<opts>;
    using SpanStorage   = ParticlesResolver<opts.with_storage(StorageMode::SPAN)>;
    return Storage::value_type::spec == spec and SpanStorage::value_type::spec == spec;
}

static_assert(storage_has_spec<LayoutMode::SoA>());
static_assert(std::is_same_v<component_t<ComponentSpec{}>, double>);
static_assert(std::is_same_v<component_t<ComponentSpec{Encoding::Float, 4}>, float>);
static_assert(
    std::is_same_v<component_t<ComponentSpec{Encoding::FixedPoint, 4}>, mkn::kul::FixedPoint<4>>);
static_assert(std::is_same_v<component_t<ComponentSpec{Encoding::Truncated, 6}>,
                             mkn::kul::TruncatedDouble<6>>);
static_assert(storage_has_spec<LayoutMode::SoAChunked>());
static_assert(ParticlesResolver<ParticlesOptions{2, LayoutMode::SoA}>::value_type::Span_t::spec
              == ParticleSpec{});


TEST(ParticleSpec, componentEncodings)
{
    auto const spec = [](ComponentSpec const delta, ComponentSpec const v,
                         ComputeReal const compute = ComputeReal::fp64) {
        return ParticleSpec{delta, v, compute};
    };
    auto const dbl = ComponentSpec{};
    auto const flt = ComponentSpec{Encoding::Float, 4};

    EXPECT_TRUE(spec({Encoding::FixedPoint, 6}, dbl).valid());
    EXPECT_TRUE(spec({Encoding::FixedPoint, 1}, dbl).valid());
    EXPECT_FALSE(spec({Encoding::FixedPoint, 7}, dbl).valid()); // past a double's mantissa
    EXPECT_FALSE(spec({Encoding::FixedPoint, 0}, dbl).valid());
    EXPECT_FALSE(spec(dbl, {Encoding::FixedPoint, 4}).valid()); // v isn't in [0, 1)

    EXPECT_TRUE(spec(dbl, {Encoding::Truncated, 2}).valid());
    EXPECT_TRUE(spec({Encoding::Truncated, 8}, {Encoding::Truncated, 4}).valid());
    EXPECT_FALSE(spec(dbl, {Encoding::Truncated, 1}).valid()); // the exponent doesn't fit

    EXPECT_FALSE(spec({Encoding::Double, 4}, dbl).valid());
    EXPECT_FALSE(spec(dbl, {Encoding::Float, 8}).valid());

    EXPECT_TRUE(spec(flt, flt, ComputeReal::fp32).valid());
    EXPECT_TRUE(spec(flt, flt).valid()); // float storage, double compute
    EXPECT_FALSE(spec(dbl, flt, ComputeReal::fp32).valid());
    EXPECT_FALSE(spec({Encoding::FixedPoint, 2}, flt, ComputeReal::fp32).valid());

    EXPECT_FALSE(spec(flt, flt).is_default());
}


// particles in a 2D chunked SoA layout of spec: each its id as weight, its delta and v from it; out
//  again (sorted) each as spec stores it: delta and v rounded once, the rest exact
template<LayoutMode layout_mode, ParticleSpec spec>
void round_trip()
{
    auto constexpr dim  = 2;
    auto constexpr opts = SimOpts{
        .dimension = dim, .layout_mode = layout_mode, .species = SpeciesSpecs{.ions = spec}};
    using Hybrid      = PLAMN_Types<opts>::Hybrid;
    using Particles_t = Hybrid::IonParticles_t;
    using Delta_t     = component_t<spec.delta>;
    using V_t         = component_t<spec.v>;
    static_assert(std::is_same_v<std::decay_t<decltype(std::declval<Particles_t&>().delta()[0][0])>,
                                 Delta_t>);
    static_assert(
        std::is_same_v<std::decay_t<decltype(std::declval<Particles_t&>().v()[0][0])>, V_t>);

    auto const layout = *TestLayout<typename Hybrid::Layout_t>{5};
    auto ps           = make_particles<Particles_t>(layout);
    std::map<double, Particle<dim>> in; // by id
    damn::core::for_each_point(layout.cells, [&](auto const& cell) {
        for (std::size_t k = 0; k < 3; ++k)
        {
            Particle<dim> p;
            p.weight() = static_cast<double>(in.size() + 1);
            for (std::size_t d = 0; d < dim; ++d)
            {
                p.iCell()[d] = cell[d];
                p.delta()[d] = std::fmod((p.weight() * (d + 1) + 0.1234567891) / 97, 1.);
            }
            p.v()          = {p.weight() / 3, -1. / (p.weight() + 7), 1e-3 * p.weight()};
            in[p.weight()] = p;
        }
    });
    for (auto const& [_, p] : in) // arrivals reserved before they are written
        ps.expect_arrival(p.iCell());
    ps.reserve_arrivals();
    for (auto const& [_, p] : in)
        ps.append_reserved(p);
    ps.sort();

    std::size_t seen = 0;
    for_each_particle(ps, [&](auto const& out) {
        auto const& p = in.at(out.weight());
        ++seen;
        EXPECT_EQ(out.iCell(), p.iCell());
        for (std::size_t d = 0; d < dim; ++d)
            EXPECT_EQ(out.delta()[d], static_cast<double>(Delta_t{p.delta()[d]}));
        for (std::size_t d = 0; d < 3; ++d)
            EXPECT_EQ(out.v()[d], static_cast<double>(V_t(p.v()[d])));
    });
    EXPECT_EQ(seen, in.size());
}

auto constexpr fixed4_float = ParticleSpec{{Encoding::FixedPoint, 4}, {Encoding::Float, 4}};
auto constexpr trunc6       = ParticleSpec{{Encoding::Truncated, 6}, {Encoding::Truncated, 6}};

// a delta just below 1: stored below 1 by every encoding, the largest such for those that round
TEST(ParticleSpec, storeDeltaStaysBelowOne)
{
    auto const stored = []<typename Stored>(std::type_identity<Stored>, double const delta) {
        Stored to{};
        store_delta(to, delta);
        return static_cast<double>(to);
    };
    for (double const delta : {1. - 0x1p-26, 1. - 0x1p-40, 0.9999999701976776, 1. - 0x1p-53})
    {
        EXPECT_LT(stored(std::type_identity<float>{}, delta), 1.) << delta;
        EXPECT_EQ(stored(std::type_identity<float>{}, delta), 1. - 0x1p-24) << delta;
        EXPECT_LT(stored(std::type_identity<mkn::kul::TruncatedDouble<4>>{}, delta), 1.);
        EXPECT_LT(stored(std::type_identity<mkn::kul::TruncatedDouble<6>>{}, delta), 1.);
        EXPECT_LT(stored(std::type_identity<mkn::kul::TruncatedDouble<2>>{}, delta), 1.);
        EXPECT_LT(stored(std::type_identity<mkn::kul::FixedPoint<4>>{}, delta), 1.);
        EXPECT_EQ(stored(std::type_identity<double>{}, delta), delta);
    }
    // TruncatedDouble<4>: 20 mantissa bits, the largest below 1 is 1 - 2^-21
    EXPECT_EQ(stored(std::type_identity<mkn::kul::TruncatedDouble<4>>{}, 1. - 0x1p-26),
              1. - 0x1p-21);
    // elsewhere as assigned
    EXPECT_EQ(stored(std::type_identity<float>{}, .25), .25);
    EXPECT_EQ(stored(std::type_identity<float>{}, 0.), 0.);
    EXPECT_EQ(stored(std::type_identity<mkn::kul::TruncatedDouble<4>>{}, .75), .75);
}

// a particle appended with a delta rounding up to 1 as a float: read back below 1, in its cell
TEST(ParticleSpec, soaChunkedFloatDeltaStaysBelowOne)
{
    auto constexpr dim  = 2;
    auto constexpr flt  = ComponentSpec{Encoding::Float, 4};
    auto constexpr opts = SimOpts{.dimension   = dim,
                                  .layout_mode = LayoutMode::SoAChunked,
                                  .species     = SpeciesSpecs{.ions = ParticleSpec{flt, flt}}};
    using Hybrid        = PLAMN_Types<opts>::Hybrid;
    auto const layout   = *TestLayout<typename Hybrid::Layout_t>{5};
    auto ps             = make_particles<Hybrid::IonParticles_t>(layout);
    Particle<dim> p;
    p.weight() = 1;
    p.iCell()  = {2, 3};
    p.delta()  = {1. - 0x1p-26, .5};
    ps.expect_arrival(p.iCell());
    ps.reserve_arrivals();
    ps.append_reserved(p);
    std::size_t seen = 0;
    for_each_particle(ps, [&](auto const& out) {
        if (out.weight() == 0)
            return;
        ++seen;
        EXPECT_EQ(out.iCell(), p.iCell());
        EXPECT_EQ(out.delta()[0], 1. - 0x1p-24);
        EXPECT_EQ(out.delta()[1], .5);
    });
    EXPECT_EQ(seen, 1u);
}

TEST(ParticleSpec, soaChunkedStoresEncoded)
{
    round_trip<LayoutMode::SoAChunked, fixed4_float>();
    round_trip<LayoutMode::SoAChunked, trunc6>();
}

} // namespace plamn::core


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
