#ifndef PLAMN_CORE_NUMERICS_PARTICLES_DEPOSITOR_PARTICLES_DEPOSITOR_DEF_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_DEPOSITOR_PARTICLES_DEPOSITOR_DEF_HPP

// what a depositor is for, and what it deposits beyond moments.hpp's DomainDeposit and
//  LevelGhostDeposit: doc/core/numerics/particles_depositor/particles_depositor.md

#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"

#include <cstdint>

namespace damn
{
enum class AllocatorMode : std::uint16_t;
} // namespace damn

namespace plamn::core
{
// what a depositor is for: its particles' layout and memory, how it runs (exec.serial: the
//  patches one after another on the calling thread)
struct DepositorSpec
{
    LayoutMode layout;
    damn::AllocatorMode alloc;
    ExecSpec exec{};
};

template<typename Particles_t>
DepositorSpec constexpr depositor_spec(ExecSpec const exec = {})
{
    return {Particles_t::layout_mode, Particles_t::alloc_mode, exec};
}

// the level ghosts split from the coarser level at both ends of its step, weighted linearly in
//  time: the old ones by 1 - alpha, the new ones by alpha
struct LevelGhostsInTime
{
    double alpha = 0;
};

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_DEPOSITOR_PARTICLES_DEPOSITOR_DEF_HPP
