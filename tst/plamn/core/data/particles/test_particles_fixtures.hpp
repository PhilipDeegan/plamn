#ifndef PLAMN_TEST_CORE_DATA_PARTICLES_TEST_PARTICLES_FIXTURES_HPP
#define PLAMN_TEST_CORE_DATA_PARTICLES_TEST_PARTICLES_FIXTURES_HPP

#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/def.hpp"
#include "test_particles.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <string>
#include <utility>

namespace plamn::core
{

// one population's arrays on one patch: a level's arrays of one slot (core::LevelParticles),
//  the names the tests use references into it
template<typename Particles_t>
struct UsableParticlesPopulation
{
    UsableParticlesPopulation(std::string const& _name, auto const& layout)
        : UsableParticlesPopulation{_name, [&] {
                                        auto const domain = make_particles<Particles_t>(layout);
                                        return std::array{domain, domain, domain, domain, domain};
                                    }()}
    {
    }

    UsableParticlesPopulation(UsableParticlesPopulation const& that)
        : UsableParticlesPopulation{
              that.name, std::array{that.domain_particles, that.patch_ghost_particles,
                                    that.level_ghost_particles, that.levelGhostParticlesOld,
                                    that.levelGhostParticlesNew}}
    {
    }

    auto& pack() { return particles_pack; }
    auto& pack() const { return particles_pack; }

    std::string name;
    LevelParticles<Particles_t> level{1};
    Particles_t& domain_particles       = level.at(ParticleArray::domain, 0, 0);
    Particles_t& patch_ghost_particles  = level.at(ParticleArray::patch_ghost, 0, 0);
    Particles_t& level_ghost_particles  = level.at(ParticleArray::level_ghost, 0, 0);
    Particles_t& levelGhostParticlesOld = level.at(ParticleArray::level_ghost_old, 0, 0);
    Particles_t& levelGhostParticlesNew = level.at(ParticleArray::level_ghost_new, 0, 0);
    PopulationParticles<Particles_t> particles_pack{&level, 0, 0};

private:
    UsableParticlesPopulation(std::string const& _name,
                              std::array<Particles_t, particle_array_kinds> arrays)
        : name{_name}
        , level{[&] {
            LevelParticles<Particles_t> level_{1};
            level_.resize(1);
            level_.make(0, [&](ParticleArray const array, std::size_t) {
                return std::move(arrays[static_cast<std::size_t>(array)]);
            });
            return level_;
        }()}
    {
    }
};




} // namespace plamn::core


#endif /* PLAMN_TEST_CORE_DATA_PARTICLES_TEST_PARTICLES_FIXTURES_HPP */
