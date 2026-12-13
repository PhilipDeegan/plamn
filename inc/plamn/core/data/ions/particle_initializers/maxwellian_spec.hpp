#ifndef PLAMN_CORE_DATA_IONS_PARTICLE_INITIALIZERS_MAXWELLIAN_SPEC_HPP
#define PLAMN_CORE_DATA_IONS_PARTICLE_INITIALIZERS_MAXWELLIAN_SPEC_HPP

// what a Maxwellian particle load is given: its profiles and how its particles are drawn
//  (maxwellian_particle_initializer.hpp loads them)

#include "plamn/initializer/data_provider.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace plamn::core
{
enum class Basis { Magnetic, Cartesian };

// how a cell's particles are drawn from its stream (MaxwellianCell::key):
//  stream:  in order from a SplitMix64 seeded with the key, each number as libstdc++'s
//           std::normal_distribution (a fresh one per velocity component) and
//           std::uniform_real_distribution make them (MaxwellianStream), a cell's particles one
//           after the other: the particles of a loader drawing the same keys with those
//  counter: counter_draws<dim> numbers a particle at its own place in the stream (Box-Muller
//           normals): any particle drawn on its own, a cell's at once (a lane each)
enum class MaxwellianDraws : std::uint8_t { stream, counter };

// a population's draws from its particle initializer's dict ("draws": stream or counter), stream
//  if not given
MaxwellianDraws maxwellian_draws_of(auto const& dict)
{
    if (!dict.contains("draws"))
        return MaxwellianDraws::stream;
    auto const name = dict["draws"].template to<std::string>();
    if (name == "stream")
        return MaxwellianDraws::stream;
    if (name == "counter")
        return MaxwellianDraws::counter;
    throw std::runtime_error("maxwellian draws: stream or counter, not " + name);
}

// a Maxwellian initializer's profiles, functions of the cells' coordinates (magneticField read for
//  Basis::Magnetic only)
struct MaxwellianProfiles
{
    using Function = plamn::initializer::InitFunction;
    Function density;
    std::array<Function, 3> bulkVelocity, thermalVelocity;
    std::array<Function, 3> magneticField{};
};

// how a population's particles are loaded: nppc in each cell whose density (with densityBackground,
//  the density's constant part, added) is at least densityCutOff, from streams keyed by seed
//  (std::random_device's if none), populationName, the level and the cell, drawn as draws says,
//  in basis; overAlloc: the arrays' room for arrivals (the layout's default if none)
struct MaxwellianSpec
{
    std::uint32_t nppc;
    std::optional<std::size_t> seed{};
    Basis basis              = Basis::Cartesian;
    double densityCutOff     = 1e-5;
    double densityBackground = 0.;
    std::string populationName{};
    std::optional<double> overAlloc{};
    MaxwellianDraws draws = MaxwellianDraws::stream;
};

} // namespace plamn::core

#endif // PLAMN_CORE_DATA_IONS_PARTICLE_INITIALIZERS_MAXWELLIAN_SPEC_HPP
