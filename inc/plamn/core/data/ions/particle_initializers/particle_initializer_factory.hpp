#ifndef PLAMN_PARTICLE_INITIALIZER_FACTORY_HPP
#define PLAMN_PARTICLE_INITIALIZER_FACTORY_HPP

#include "plamn/initializer/data_provider.hpp"

#include "maxwellian_particle_initializer.hpp" // IWYU pragma: keep (create makes one)
#include "maxwellian_spec.hpp"
#include "particle_initializer.hpp"
#include "plamn/core/def.hpp"

#include "dict.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace plamn
{
namespace core
{
    template<typename Particles, typename Layout>
    class ParticleInitializerFactory
    {
        using ParticleInitializerT      = ParticleInitializer<Particles, Layout>;
        static constexpr auto dimension = Layout::dimension;


    public:
        MKN_KUL_FN_SIG_RET static std::unique_ptr<ParticleInitializerT>
        create(plamn::initializer::Dict const& dict, std::string const& populationName = "")
        {
            using FunctionType = plamn::initializer::InitFunction;

            auto initializerName = dict["name"].template to<std::string>();

            if (initializerName == "maxwellian")
            {
                auto& density = dict["density"].template to<FunctionType>();

                auto& bulkVelx = dict["bulk_velocity_x"].template to<FunctionType>();

                auto& bulkVely = dict["bulk_velocity_y"].template to<FunctionType>();

                auto& bulkVelz = dict["bulk_velocity_z"].template to<FunctionType>();

                auto& vthx = dict["thermal_velocity_x"].template to<FunctionType>();

                auto& vthy = dict["thermal_velocity_y"].template to<FunctionType>();

                auto& vthz = dict["thermal_velocity_z"].template to<FunctionType>();

                auto densityCutOff = cppdict::get_value(dict, "density_cut_off", double{1e-16});

                // the density's constant part, added to the density function
                auto densityBackground = cppdict::get_value(dict, "density_background", double{0.});

                auto nbrPartPerCell = dict["nbr_part_per_cell"].template to<int>();

                auto basisName = dict["basis"].template to<std::string>();

                std::array<FunctionType, 3> v = {bulkVelx, bulkVely, bulkVelz};

                std::array<FunctionType, 3> vth = {vthx, vthy, vthz};

                std::optional<std::size_t> seed;
                if (dict.contains("init") && dict["init"].contains("seed"))
                    seed = dict["init"]["seed"].template to<std::optional<std::size_t>>();

                MaxwellianProfiles profiles{density, v, vth};
                MaxwellianSpec spec{.nppc              = static_cast<std::uint32_t>(nbrPartPerCell),
                                    .seed              = seed,
                                    .densityCutOff     = densityCutOff,
                                    .densityBackground = densityBackground,
                                    .populationName    = populationName,
                                    .overAlloc         = .05,
                                    .draws             = maxwellian_draws_of(dict)};

                if (basisName == "cartesian")
                {
                    return std::make_unique<MaxwellianParticleInitializer<Particles, Layout>>(
                        profiles, spec);
                }
                else if (basisName == "magnetic")
                {
                    profiles.magneticField[0] = dict["magnetic_x"].template to<FunctionType>();
                    profiles.magneticField[1] = dict["magnetic_y"].template to<FunctionType>();
                    profiles.magneticField[2] = dict["magnetic_z"].template to<FunctionType>();
                    spec.basis                = Basis::Magnetic;

                    return std::make_unique<MaxwellianParticleInitializer<Particles, Layout>>(
                        profiles, spec);
                }
            }
            throw std::runtime_error("plamn: unknown particle initializer " + initializerName
                                     + " (basis " + cppdict::get_value(dict, "basis", std::string{})
                                     + ")");
        }
    };

} // namespace core

} // namespace plamn

#endif
