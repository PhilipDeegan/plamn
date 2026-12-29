#ifndef PLAMN_CORE_DATA_PARTICLES_PARTICLES_DEF_HPP
#define PLAMN_CORE_DATA_PARTICLES_PARTICLES_DEF_HPP

#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particle_spec.hpp"    // IWYU pragma: export
#include "plamn/core/data/particles/particles_layout.hpp" // IWYU pragma: export
#include "plamn/core/def.hpp"

#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/memory/allocators.hpp"

#include "mkn/kul/env.hpp"
#include "mkn/kul/std/array.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

namespace damn::core
{
template<typename Type, std::size_t dim>
class Point;
} // namespace damn::core

namespace plamn::core
{
// room for the particles arriving later, without growing the storage: a fraction (over_alloc) of
//  the particles of the border cells of the storage's region (a patch's, a tile's, a cell's), where
//  arrivals land; each layout places it its own way (flat: capacity, chunked: gaps between the
//  cells' chunks, which take the moves inside the patch too, hence more)
template<LayoutMode layout>
double constexpr default_over_alloc = is_chunked(layout) ? 1. : .05;

// the run's: PLAMN_OVER_ALLOC (every layout's), else the layout's default (read once)
template<LayoutMode layout>
double over_alloc_fraction()
{
    static double const fraction
        = mkn::kul::env::get_as("PLAMN_OVER_ALLOC", default_over_alloc<layout>);
    return fraction;
}


// particle columns' memory: on the device not constructed (kernels write every value), on the host
//  aligned in AVX builds (the vectorised pushes' loads)
auto constexpr particle_allocation(damn::AllocatorMode const mode)
{
    if (mode == damn::AllocatorMode::GPU_UNIFIED)
        return damn::AllocationSpec{damn::Allocators::device, false};
    if (damn::CompileOptions::WithMknAVX)
        return damn::AllocationSpec{damn::Allocators::aligned};
    return damn::AllocationSpec{damn::Allocators::cpu};
}


// a particle is in a box if its cell is
template<typename Particle>
MKN_KUL_FN_SIG_RET auto DAMN_ALL isIn(Particle const& particle,
                                      damn::core::Box<int, Particle::dimension> const& box)
    -> decltype(isIn(particle.iCell(), box), bool())
{
    return isIn(particle.iCell(), box);
}



// a tiled particle array, whatever its cv/ref: what the tile/untiled overloads branch on
template<typename P>
concept TiledParticles = is_tiled(std::decay_t<P>::layout_mode);

// for a forwarding constructor: a self-type first argument (e.g. a non-const This&) excluded,
//  else it is an exact match beating the copy constructor's This const&
template<typename This, typename Super, typename... Args>
bool consteval self_excluding_constructible()
{
    using Tup = std::tuple<Args...>;

    bool constexpr base = std::is_constructible_v<Super, Args&&...>;
    if constexpr (std::tuple_size_v<Tup> > 0)
    {
        bool constexpr isself = std::is_same_v<std::decay_t<std::tuple_element_t<0, Tup>>, This>;
        return !isself and base;
    }
    else
        return base;
}

enum class StorageMode : std::uint16_t { ARRAY = 0, VECTOR, SPAN };

enum class ParticleType : std::uint16_t { Domain = 0, Ghost, PatchGhost, LevelGhost, All };


struct ParticlesOptions
{
    std::size_t dim                = 1;
    LayoutMode layout_mode         = LayoutMode::AoSMapped;
    StorageMode storage_mode       = StorageMode::VECTOR;
    damn::AllocatorMode alloc_mode = damn::AllocatorMode::CPU;
    bool _const_                   = 0; // sometimes needed
    ParticleSpec particle{};            // storage / compute precision: particle_spec.hpp

    auto constexpr with_layout(LayoutMode const lm) const
    {
        auto copy        = *this;
        copy.layout_mode = lm;
        return copy;
    }
    auto constexpr with_storage(StorageMode const sm) const
    {
        auto copy         = *this;
        copy.storage_mode = sm;
        return copy;
    }
    auto constexpr with_alloc(damn::AllocatorMode const am) const
    {
        auto copy       = *this;
        copy.alloc_mode = am;
        return copy;
    }
};



template<std::size_t dim>
struct ParticleDefaults
{
    using Particle_t = Particle<dim>;
};


// carries where a particle came from when registering a move with move_check;
// per-cell layouts read icell (old AMR cell)
template<std::size_t dim>
struct ParticleTracker
{
    std::array<int, dim> icell{};
};

// tiled layouts additionally read the index of the tile holding the particle
template<std::size_t dim>
struct TiledParticleTracker
{
    std::array<int, dim> icell{};
    std::uint32_t tile{};
};

// level ghost moves resolve differently: ghost cells are clamp-owned by border tiles,
// leaving the ghost box means deletion — distinct type so move_check can dispatch
template<std::size_t dim>
struct TiledLevelGhostParticleTracker
{
    std::array<int, dim> icell{};
    std::uint32_t tile{};
};


// the tracker kind is a compile-time function of the layout and the particle type
template<LayoutMode layout_mode, ParticleType particle_type, std::size_t dim>
using ParticleTracker_t = std::conditional_t<
    is_tiled(layout_mode),
    std::conditional_t<particle_type == ParticleType::LevelGhost,
                       TiledLevelGhostParticleTracker<dim>, TiledParticleTracker<dim>>,
    ParticleTracker<dim>>;

template<LayoutMode layout_mode, ParticleType particle_type, std::size_t dim>
auto make_particle_tracker(auto&&... args) DAMN_ALL
{
    return ParticleTracker_t<layout_mode, particle_type, dim>{args...};
}


template<typename R = std::uint32_t, std::size_t dim>
auto as_local_cell(std::array<int, dim> const& lower, std::array<int, dim> const& icell) DAMN_ALL
{
    return mkn::kul::array_minus<R>(icell, lower);
}
template<std::size_t dim>
auto as_local_cell(damn::core::Box<int, dim> const& box, std::array<int, dim> const& icell) DAMN_ALL
{
    return as_local_cell(box.lower.toArray(), icell);
}
template<std::size_t dim>
auto as_local_cell(damn::core::Box<int, dim> const& box,
                   damn::core::Point<int, dim> const& icell) DAMN_ALL
{
    return as_local_cell(box.lower.toArray(), icell.toArray());
}

template<typename I0, typename I1> // support const vs non-const iterators
auto it_dist(I0&& i0, I1&& i1)
{
    auto const& begin = i0;
    auto const& pos   = i1;
    auto d            = std::distance(begin, pos);
    DAMN_ASSERT(d < 1e18); // should never happen // eg 2635249153387078728
    return d;
}


// !!! TODO(cell-jump-limit): TEMPORARY, REMOVE WITH THE CELL JUMP LIMIT !!!
// cells to map around the particle ghost box, so the selectors (cell map partitions) see every
// particle a push can produce. A half push moves a particle up to 2 cells (Boris throws past
// that): level ghosts are selected after each half push, up to 2 cells past the ghost box;
// domain particles after both, up to 4 cells past the domain, which is the ghost box shrunk by
// the particle ghost width.
// the cell jump limit makes this irrelevant: domain particles throw before leaving the ghost box,
// level ghosts out of it are dropped by a predicate before interpolation, not through the cell map.
// Then remove this and the margin in make_particles below (grep "cell-jump-limit").
MKN_KUL_FN_SIG_RET int constexpr particleMapMargin(int const particleGhostWidth)
{
    return std::max(2, 4 - particleGhostWidth);
}

// tiling: a tiled layout's tile sets', null: damn's default_tiling()
template<typename Particles_t, typename T, std::size_t D>
Particles_t make_particles(damn::core::Box<T, D> const& box, std::size_t const ghost_cells,
                           damn::core::TilingSpec const* const tiling = nullptr)
{
    static_assert(Particles_t::storage_mode == StorageMode::VECTOR);

    using enum LayoutMode;
    if constexpr (is_tiled(Particles_t::layout_mode))
        return Particles_t{box, ghost_cells, tiling ? *tiling : damn::core::default_tiling()};
    else if constexpr (is_per_cell(Particles_t::layout_mode))
        return Particles_t{box, ghost_cells};
    else if constexpr (is_mapped(Particles_t::layout_mode) or is_chunked(Particles_t::layout_mode))
    {
        // !!! TODO(cell-jump-limit): TEMPORARY margin, back to grow(box, ghost_cells) !!!
        int const ghosts = static_cast<int>(ghost_cells);
        return Particles_t{damn::core::grow(box, ghosts + particleMapMargin(ghosts))};
    }
    else
        return Particles_t{};
}

// tile sets also take the layout's clusters
template<typename Particles_t, typename Layout_t>
Particles_t make_particles(Layout_t const& layout)
{
    auto particles = make_particles<Particles_t>(
        layout.cells, Layout_t::options.particle_ghost_width, layout.tiling);
    if constexpr (requires { particles.clusters; })
        particles.clusters = layout.clusters;
    return particles;
}



} // namespace plamn::core


#endif /*PLAMN_CORE_DATA_PARTICLES_PARTICLES_DEF_HPP*/
