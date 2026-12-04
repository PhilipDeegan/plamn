#ifndef PLAMN_CORE_NUMERICS_PARTICLES_DEPOSITOR_PARTICLES_DEPOSITOR_DEF_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_DEPOSITOR_PARTICLES_DEPOSITOR_DEF_HPP

// what a depositor is for: doc/core/numerics/particles_depositor/particles_depositor.md

#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"

#include <cstdint>

namespace damn
{
enum class AllocatorMode : std::uint16_t;
} // namespace damn

namespace plamn::core
{
enum class LayoutMode : std::uint16_t;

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

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_DEPOSITOR_PARTICLES_DEPOSITOR_DEF_HPP
