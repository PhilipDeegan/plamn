#ifndef PLAMN_CORE_DATA_PARTICLES_PARTICLES_MEMORY_HPP
#define PLAMN_CORE_DATA_PARTICLES_PARTICLES_MEMORY_HPP

// a particle array's memory: its particles' bytes and what its storage holds (capacity, gaps
//  included), per storage kind: SoA columns, an AoS vector, a tile set's or a per cell array's
//  inner arrays summed. Cell maps, chunk layouts and staging are not counted (scratch in
//  memory reports)

#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_layout.hpp"

#include <cstddef>
#include <tuple>
#include <type_traits>

namespace plamn::core
{
struct ArrayMemory
{
    std::size_t particles = 0; // without gaps
    std::size_t used      = 0; // the particles' bytes
    std::size_t allocated = 0; // the storage's bytes, gaps and spare capacity included

    ArrayMemory& operator+=(ArrayMemory const& that)
    {
        particles += that.particles;
        used += that.used;
        allocated += that.allocated;
        return *this;
    }
};

template<auto o>
ArrayMemory particle_memory(Particles<o> const& particles);

namespace detail
{
    template<typename Array>
    std::size_t particles_of(Array const& arr)
    {
        if constexpr (requires { particle_count(arr); })
            return particle_count(arr);
        else
            return arr.size();
    }

    // a leaf array: SoA columns, else one vector of particles
    template<typename Array>
    ArrayMemory storage_memory(Array const& arr)
    {
        std::size_t const n = particles_of(arr);
        if constexpr (requires { arr.as_tuple(); })
        {
            std::size_t slot = 0, allocated = 0;
            auto const add = [&](auto const& column) {
                auto constexpr bytes
                    = sizeof(typename std::remove_cvref_t<decltype(column)>::value_type);
                slot += bytes;
                allocated += column.capacity() * bytes;
            };
            std::apply([&](auto const&... columns) { (add(columns), ...); }, arr.as_tuple());
            return {n, n * slot, allocated};
        }
        else
        {
            using Particle_t = std::remove_cvref_t<Array>::value_type;
            return {n, n * sizeof(Particle_t), arr.capacity() * sizeof(Particle_t)};
        }
    }
} // namespace detail

template<auto o>
ArrayMemory particle_memory(Particles<o> const& particles)
{
    if constexpr (is_tiled(o.layout_mode))
    {
        ArrayMemory m;
        for (auto const& tile : particles())
            m += particle_memory(tile());
        return m;
    }
    else if constexpr (is_per_cell(o.layout_mode))
    {
        ArrayMemory m;
        auto const& cells = particles();
        for (std::size_t i = 0; i < cells.size(); ++i)
            m += detail::storage_memory(cells.data()[i]);
        return m;
    }
    else
        return detail::storage_memory(particles);
}

} // namespace plamn::core

#endif /* PLAMN_CORE_DATA_PARTICLES_PARTICLES_MEMORY_HPP */
