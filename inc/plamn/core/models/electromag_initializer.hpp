#ifndef PLAMN_CORE_MODELS_ELECTROMAG_INITIALIZER_HPP
#define PLAMN_CORE_MODELS_ELECTROMAG_INITIALIZER_HPP

// sets an Electromag from the input's simulation/electromag: B from the magnetic initializer
// functions; E is left to the model (Ohm's law)

#include "plamn/core/data/field/initializers/field_user_initializer.hpp"

#include "plamn/input/population.hpp"
#include "plamn/input/simulation.hpp"

#include "damn/core/data/grid/component.hpp"

#include <array>
#include <cstddef>

namespace plamn::core
{
template<std::size_t dim>
struct ElectromagInitializer
{
    // em: the input's, outliving the initializer
    explicit ElectromagInitializer(input::Electromag const& em)
        : B{em.magnetic}
    {
    }

    template<typename Electromag, typename Layout>
    void operator()(Electromag& em, Layout const& layout) const
    {
        FieldUserFunctionInitializer::initialize(em.B.getComponent(damn::core::Component::X),
                                                 layout, B[0].function);
        FieldUserFunctionInitializer::initialize(em.B.getComponent(damn::core::Component::Y),
                                                 layout, B[1].function);
        FieldUserFunctionInitializer::initialize(em.B.getComponent(damn::core::Component::Z),
                                                 layout, B[2].function);
    }

    std::array<input::Profile, 3> const& B;
};

} // namespace plamn::core

#endif // PLAMN_CORE_MODELS_ELECTROMAG_INITIALIZER_HPP
