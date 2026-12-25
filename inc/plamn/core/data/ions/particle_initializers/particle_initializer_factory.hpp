#ifndef PLAMN_PARTICLE_INITIALIZER_FACTORY_HPP
#define PLAMN_PARTICLE_INITIALIZER_FACTORY_HPP

#include "maxwellian_particle_initializer.hpp"
#include "maxwellian_spec.hpp"
#include "particle_initializer.hpp"
#include "plamn/core/def.hpp"

#include "plamn/input/population.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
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
        using Maxwellian = MaxwellianParticleInitializer<Particles, Layout>;

        // a population's initializer from its input: a Maxwellian
        MKN_KUL_FN_SIG_RET static std::unique_ptr<ParticleInitializerT>
        create(input::Population const& pop)
        {
            return std::make_unique<Maxwellian>(maxwellian(pop));
        }

        MKN_KUL_FN_SIG_RET static Maxwellian maxwellian(input::Population const& pop)
        {
            auto const functions = [](auto const& profiles) {
                return std::array{profiles[0].function, profiles[1].function, profiles[2].function};
            };
            MaxwellianProfiles profiles{pop.density.function, functions(pop.bulk_velocity),
                                        functions(pop.thermal_velocity)};
            MaxwellianSpec spec{.nppc          = static_cast<std::uint32_t>(pop.nbr_part_per_cell),
                                .seed          = pop.seed,
                                .densityCutOff = pop.density_cut_off,
                                .densityBackground = pop.density_background,
                                .populationName    = pop.name,
                                .overAlloc         = .05,
                                .draws             = pop.draws};
            if (pop.basis == Basis::Magnetic)
            {
                profiles.magneticField = functions(pop.magnetic);
                spec.basis             = Basis::Magnetic;
            }
            return Maxwellian{profiles, spec};
        }
    };

} // namespace core

} // namespace plamn

#endif
