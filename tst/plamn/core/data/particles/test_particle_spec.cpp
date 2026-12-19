// ParticleSpec: the encodings / byte counts accepted, and the defaults giving today's types

#include "plamn/core/data/particles/particle_spec.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/plamn_core.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "gtest/gtest.h"

#include <cstddef>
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

} // namespace plamn::core


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
