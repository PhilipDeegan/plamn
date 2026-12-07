#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_PARTICLES_SYNCHRONISED_MOVER_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_PARTICLES_SYNCHRONISED_MOVER_HPP

// pushes a level's ion populations, places the pushed particles in their arrays and deposits
//  their moments, a mover per particle layout:
//  doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md

#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/movers/aos_mapped_mover.hpp" // IWYU pragma: export
#include "plamn/core/numerics/particles_synchronised_mover/movers/flat_mover.hpp" // IWYU pragma: export
#include "plamn/core/numerics/particles_synchronised_mover/movers/tiled_mover.hpp" // IWYU pragma: export
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/syncing/particles_syncing.hpp" // IWYU pragma: export

#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/memory/allocators.hpp"
#if DAMN_HAVE_MKN_GPU
#include "plamn/core/numerics/particles_synchronised_mover/movers/tiled_mover_mkn.hpp" // IWYU pragma: export
#endif

#include <cassert>
#include <type_traits>

namespace plamn::core
{
namespace detail
{
    // layouts in unified memory update on the device: mkn_xyz::ParallelParticlesSynchronisedMover
    template<typename Particles_t, typename Layout>
    using TiledParticlesSynchronisedMoverFor_t =
#if DAMN_HAVE_MKN_GPU
        std::conditional_t<Particles_t::alloc_mode == damn::AllocatorMode::GPU_UNIFIED,
                           mkn_xyz::ParallelParticlesSynchronisedMover<Particles_t, Layout>,
                           ParallelParticlesSynchronisedMover<Particles_t, Layout>>;
#else
        ParallelParticlesSynchronisedMover<Particles_t, Layout>;
#endif
    // the movers not on MoverSpec yet: unified memory on the device
    //  (mkn_xyz::ParallelParticlesSynchronisedMover), tiled fields or not (tiled particles over
    //  untiled fields, SoAChunkedWinTS: windows, the flat mover)
    template<typename Particles_t, typename Layout>
    using LevelMoverFor_t
        = std::conditional_t<tiles_fields(Particles_t::layout_mode)
                                 or Particles_t::alloc_mode == damn::AllocatorMode::GPU_UNIFIED,
                             TiledParticlesSynchronisedMoverFor_t<Particles_t, Layout>,
                             FlatParallelParticlesSynchronisedMover<Particles_t, Layout>>;

    // serial: damn's pools run one task at a time
    inline bool serial_pools()
    {
        using Pool = damn::core::ThreadPool;
        return Pool::synchronous or (Pool::n_pools == 1 and Pool::threads_per_pool == 1);
    }
} // namespace detail

// the other layouts: a level's patches on damn's pools (or mkn.gpu's streams), by the movers not
//  on MoverSpec yet
template<MoverSpec spec, typename Accessor_t>
class ParticlesSynchronisedMover
{
    using Particles_t = Accessor_t::Model_t::particles_type;
    using Mover_t     = detail::LevelMoverFor_t<Particles_t, typename Accessor_t::Layout_t>;

public:
    explicit ParticlesSynchronisedMover(Accessor_t& accessor_)
        : accessor{accessor_}
    {
        if constexpr (spec.exec.serial)
            assert(detail::serial_pools());
    }

    void move_copy(PatchBoxings auto const& boxings, double const dt)
    {
        Mover_t{}.updatePopulations(accessor, boxings, dt, UpdaterMode::domain_only);
    }
    void move(PatchBoxings auto const& boxings, double const dt)
    {
        Mover_t{}.updatePopulations(accessor, boxings, dt, UpdaterMode::all);
    }

    template<MoveSpec mspec, DepositSpec deposit_spec = DepositSpec{}>
    void update(PatchBoxings auto const& boxings, double const dt)
    {
        Mover_t{}.template update<mspec, deposit_spec>(accessor, boxings, dt);
    }

    static void depositDomain(auto& ions, auto const& layout)
    {
        Mover_t::depositDomain(ions, layout);
    }

    // after the domain deposit: a layout's particles left in other tiles' cells (SoAChunkedWinTS's
    //  rings, the push's sync leaves them there) to the tiles owning them
    // whether settle() does anything
    static constexpr bool settles = requires { requires Mover_t::template settles<Accessor_t>; };

    void settle()
        requires requires(Accessor_t& a) { Mover_t::settle(a); }
    {
        Mover_t::settle(accessor);
    }
    void settle()
        requires(!requires(Accessor_t& a) { Mover_t::settle(a); })
    {
    }
    // settle() as a callable bound to this thread's push (its graph), to run on another thread
    auto settler() const
        requires(settles)
    {
        return Mover_t::settler(accessor);
    }

private:
    Accessor_t& accessor;
};

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_PARTICLES_SYNCHRONISED_MOVER_HPP
