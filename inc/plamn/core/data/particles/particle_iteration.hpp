#ifndef PLAMN_CORE_DATA_PARTICLES_PARTICLE_ITERATION_HPP
#define PLAMN_CORE_DATA_PARTICLES_PARTICLE_ITERATION_HPP

// the particles of an array whatever its layout

#include "plamn/core/data/particles/particles_def.hpp"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace plamn::core
{

template<typename P>
concept PerCellParticles_c = is_per_cell(std::decay_t<P>::layout_mode);
template<typename P>
concept SlotCelledParticles_c // a slot's cell its chunk's (no iCell column), one array (not tiles)
    = !TiledParticles<P> and requires { std::decay_t<P>::cells_in_slots; }
      and !std::decay_t<P>::cells_in_slots;
template<typename P>
concept GappedSlotsParticles_c // chunked, a slot's cell in it (AoS4SoAChunked): gaps of weight 0
    = !TiledParticles<P> and is_chunked(std::decay_t<P>::layout_mode) and !SlotCelledParticles_c<P>;

// tile by tile, cell by cell; SoA columns as a Particle copy (plain SoA's every slot), SoAChunked
//  chunk by chunk (its particles, not its gaps)
void for_each_particle(TiledParticles auto const& particles, auto&& fn)
{
    for (auto const& tile : particles())
        for_each_particle(tile(), fn);
}
void for_each_particle(auto const& particles, auto&& fn)
    requires(!TiledParticles<decltype(particles)> and PerCellParticles_c<decltype(particles)>)
{
    for (auto const& cell : particles())
        for_each_particle(cell, fn);
}
void for_each_particle(SlotCelledParticles_c auto const& particles, auto&& fn)
{
    particles.for_each_particle(fn);
}
// every slot but the gaps: sorted or not (appended since, the offsets stale)
void for_each_particle(GappedSlotsParticles_c auto const& particles, auto&& fn)
{
    for (std::size_t i = 0; i < particles.size(); ++i)
        if (particles[i].weight() != 0)
            fn(particles[i]);
}
void for_each_particle(auto const& particles, auto&& fn)
    requires(!TiledParticles<decltype(particles)> and !PerCellParticles_c<decltype(particles)>
             and !SlotCelledParticles_c<decltype(particles)>
             and !GappedSlotsParticles_c<decltype(particles)>)
{
    for (std::size_t i = 0; i < particles.size(); ++i)
        if constexpr (requires { particles.copy(i); }) // SoA columns: a Particle
            fn(particles.copy(i));
        else
            fn(particles[i]);
}

// in for_each_particle's order. Tiled, per cell: a walk over the tiles' / cells' sizes, for
//  occasional access only
decltype(auto) particle_at(TiledParticles auto& particles, std::size_t i)
{
    for (auto& tile : particles())
    {
        if (i < tile().size())
            return particle_at(tile(), i);
        i -= tile().size();
    }
    throw std::out_of_range("plamn::core::particle_at: past the last tile");
}
decltype(auto) particle_at(auto& particles, std::size_t i)
    requires(!TiledParticles<decltype(particles)> and PerCellParticles_c<decltype(particles)>)
{
    for (auto& cell : particles())
    {
        if (i < cell.size())
            return particle_at(cell, i);
        i -= cell.size();
    }
    throw std::out_of_range("plamn::core::particle_at: past the last cell");
}
// a slot's cell its chunk's: a copy, chunk by chunk (its particles, not its gaps)
auto particle_at(SlotCelledParticles_c auto& particles, std::size_t i)
{
    std::optional<decltype(particles.copy(std::size_t{}, particles.slot_cell(std::size_t{})))> out;
    particles.for_each_cell([&](auto const& cell, std::size_t const b, std::size_t const size) {
        if (out)
            return;
        if (i < size)
            out.emplace(particles.copy(b + i, cell));
        else
            i -= size;
    });
    if (!out)
        throw std::out_of_range("plamn::core::particle_at: past the last chunk");
    return *out;
}
decltype(auto) particle_at(auto& particles, std::size_t const i)
    requires(!TiledParticles<decltype(particles)> and !PerCellParticles_c<decltype(particles)>
             and !SlotCelledParticles_c<decltype(particles)>)
{
    return particles[i];
}

} // namespace plamn::core

#endif // PLAMN_CORE_DATA_PARTICLES_PARTICLE_ITERATION_HPP
