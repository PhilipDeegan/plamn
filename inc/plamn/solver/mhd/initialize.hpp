#ifndef PLAMN_SOLVER_MHD_INITIALIZE_HPP
#define PLAMN_SOLVER_MHD_INITIALIZE_HPP

// an MHD patch's advanced state from the input's mhd_state (input/simulation.hpp): density,
//  velocity, magnetic and pressure give the primitive state on the patch's ghost boxes, converted
//  to the conservative one (the model's heat capacity ratio). Its ghosts past a neighbour or a
//  physical boundary are the level's to fill after

#include "plamn/core/data/field/initializers/field_user_initializer.hpp"
#include "plamn/core/numerics/primitive_conservative/primitive_conservative_transformer.hpp"

#include "plamn/solver/mhd/model.hpp"

#include "plamn/input/population.hpp"
#include "plamn/input/simulation.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace damn::core
{
enum class Component : std::uint16_t;
} // namespace damn::core

namespace plamn::solver::mhd
{
template<auto opts>
void initialize_state(MHDModel<opts> const& model, typename MHDModel<opts>::Patch_t& patch,
                      input::MhdState const& state)
{
    using core::FieldUserFunctionInitializer;
    auto const& layout = patch.layout;
    auto& u            = patch.states[0];
    auto const vector  = [&](auto& v, std::array<input::Profile, 3> const& profiles) {
        for (std::size_t c = 0; c < 3; ++c)
            FieldUserFunctionInitializer::initialize(
                v.getComponent(static_cast<damn::core::Component>(c)), layout,
                profiles[c].function);
    };
    FieldUserFunctionInitializer::initialize(u.rho, layout, state.density.function);
    vector(u.V, state.velocity);
    vector(u.B, state.magnetic);
    FieldUserFunctionInitializer::initialize(u.P, layout, state.pressure.function);
    core::PrimitiveConservativeTransformer{model.gamma}.to_conservative(layout, u.rho, u.V, u.B,
                                                                        u.P, u.rhoV, u.Etot);
}

} // namespace plamn::solver::mhd

#endif // PLAMN_SOLVER_MHD_INITIALIZE_HPP
