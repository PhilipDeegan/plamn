#ifndef PLAMN_SOLVER_FULLY_KINETIC_PARTICLE_ROUTES_HPP
#define PLAMN_SOLVER_FULLY_KINETIC_PARTICLE_ROUTES_HPP

// a fully kinetic model's particle schedules, per species: each species its own particle type,
//  its arrays reached through it (amr/particle_access.hpp's accessors, a species at a time)


#include "plamn/core/data/particles/level_particles.hpp"

#include "plamn/amr/particle_access.hpp"
#include "plamn/amr/resources.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace damn::amr
{
struct ResourcePair;
} // namespace damn::amr

namespace plamn::solver::fully_kinetic
{
using core::ParticleArray;

// a patch's species S's population pop's array, as damn's copies take it
template<typename Patch, std::size_t S, ParticleArray array>
struct SpeciesArray
{
    std::size_t pop;
    auto operator()(auto& data) const
    {
        auto& species = data->template species<S>();
        return amr::particle_resource<Patch::particle_ghost_width>(
            species.particles(*data, array, pop));
    }
};

template<typename Patch, std::size_t S, ParticleArray src_array, ParticleArray dst_array>
    requires(amr::ParticleSourceArray<src_array> and amr::ParticleDestinationArray<dst_array>)
struct SpeciesCopyAccess
{
    SpeciesArray<Patch, S, src_array> src_;
    SpeciesArray<Patch, S, dst_array> dst_;
    auto src(auto& data) const { return src_(data); }
    auto dst(auto& data) const { return dst_(data); }
};

// species S's populations' src arrays copied into dst, by the arrays' resource names
template<typename Patch, std::size_t S, ParticleArray src, ParticleArray dst>
struct SpeciesCopies
{
    using Patch_t = Patch;
    std::vector<damn::amr::ResourcePair> pairs;
    std::vector<SpeciesCopyAccess<Patch, S, src, dst>> access;

    explicit SpeciesCopies(std::vector<std::string> const& populations)
    {
        for (std::size_t i = 0; i < populations.size(); ++i)
        {
            pairs.push_back({amr::array_name<Patch, src>(populations[i]),
                             amr::array_name<Patch, dst>(populations[i])});
            access.push_back({{i}, {i}});
        }
    }
};

// the patch ghosts (particles that left their patch) to the domain of the patch owning their
//  cell, per species
template<typename Patch>
struct ParticleRoutes
{
    using PA = ParticleArray;
    SpeciesCopies<Patch, Patch::ion_species, PA::patch_ghost, PA::domain> ions_leaving;
    SpeciesCopies<Patch, Patch::electron_species, PA::patch_ghost, PA::domain> electrons_leaving;

    ParticleRoutes(std::vector<std::string> const& ions, std::vector<std::string> const& electrons)
        : ions_leaving{ions}
        , electrons_leaving{electrons}
    {
    }
};

} // namespace plamn::solver::fully_kinetic

#endif // PLAMN_SOLVER_FULLY_KINETIC_PARTICLE_ROUTES_HPP
