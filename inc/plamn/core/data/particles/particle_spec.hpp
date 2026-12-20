#ifndef PLAMN_CORE_DATA_PARTICLES_PARTICLE_SPEC_HPP
#define PLAMN_CORE_DATA_PARTICLES_PARTICLE_SPEC_HPP

// how a species' particles are stored and computed in: doc/core/data/particles/particle_spec.md.
//  Compile time (ParticlesOptions / SimOpts members); the defaults are doubles throughout

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/precision.hpp"

#include <cstdint>
#include <type_traits>

namespace plamn::core
{


// a component's storage: a double, a float, mkn.kul's FixedPoint<bytes> (a delta: [0, 1)) or
//  Truncated<double, bytes> (a double's top bytes)
enum class Encoding : std::uint8_t { Double = 0, Float, FixedPoint, Truncated };

// the real type a species' pushes and deposits compute in
enum class ComputeReal : std::uint8_t { fp64 = 0, fp32 };


struct ComponentSpec
{
    Encoding encoding  = Encoding::Double;
    std::uint8_t bytes = 8;

    bool constexpr operator==(ComponentSpec const&) const = default;
};


struct ParticleSpec
{
    ComponentSpec delta{};
    ComponentSpec v{};
    ComputeReal compute = ComputeReal::fp64;

    bool constexpr operator==(ParticleSpec const&) const = default;

    MKN_KUL_FN_SIG_RET bool constexpr is_default() const { return *this == ParticleSpec{}; }
    MKN_KUL_FN_SIG_RET bool constexpr valid() const;
};


// per species: electrons for fully kinetic electrons, unused until then
struct SpeciesSpecs
{
    ParticleSpec ions{};
    ParticleSpec electrons{};

    bool constexpr operator==(SpeciesSpecs const&) const = default;
};


} // namespace plamn::core


namespace plamn::core::detail
{

MKN_KUL_FN_SIG_RET bool constexpr valid(ComponentSpec const spec, bool const fixed_point_allowed)
{
    switch (spec.encoding)
    {
        case Encoding::Double: return spec.bytes == 8;
        case Encoding::Float: return spec.bytes == 4;
        case Encoding::FixedPoint: // within a double's 53 bit mantissa
            return fixed_point_allowed and spec.bytes >= 1 and spec.bytes <= 6;
        case Encoding::Truncated: return spec.bytes >= 2 and spec.bytes <= 8;
    }
    return false;
}

// only the chosen branch's type named: a FixedPoint<8> would not compile
template<ComponentSpec c>
auto constexpr component()
{
    if constexpr (c.encoding == Encoding::Double)
        return std::type_identity<double>{};
    else if constexpr (c.encoding == Encoding::Float)
        return std::type_identity<float>{};
    else if constexpr (c.encoding == Encoding::FixedPoint)
        return std::type_identity<mkn::kul::FixedPoint<c.bytes>>{};
    else
        return std::type_identity<mkn::kul::TruncatedDouble<c.bytes>>{};
}

} // namespace plamn::core::detail


namespace plamn::core
{

// fp32 compute only from float storage: nothing stored finer than it computes in
bool constexpr ParticleSpec::valid() const
{
    bool const floats = delta.encoding == Encoding::Float and v.encoding == Encoding::Float;
    return detail::valid(delta, true) and detail::valid(v, false)
           and (compute == ComputeReal::fp64 or floats);
}


// a component's stored type: reads convert to double, assignments from one encode
template<ComponentSpec c>
using component_t = typename decltype(detail::component<c>())::type;


} // namespace plamn::core

#endif /* PLAMN_CORE_DATA_PARTICLES_PARTICLE_SPEC_HPP */
