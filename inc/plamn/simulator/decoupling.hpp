#ifndef PLAMN_SIMULATOR_DECOUPLING_HPP
#define PLAMN_SIMULATOR_DECOUPLING_HPP

// a level's cells decoupled from its finer level, chopped apart from the coupled ones:
//  doc/simulator/decoupling.md, damn's doc/amr/decompose.md#coupling. The input's
//  (input/decoupling.hpp)

#include "plamn/input/decoupling.hpp" // IWYU pragma: export (the simulator's names are its)

#include "damn/amr/coupling.hpp"

namespace plamn
{
using input::DecouplingBand;
using input::DecouplingMode;
using input::DecouplingNone;
using DecouplingSpec = input::Decoupling;

// damn's coupling of a spec, band < 0 given the model's (interpolation ghost width + 1)
inline damn::amr::Coupling coupling_of(DecouplingSpec const& spec, int const model_band)
{
    if (spec.mode != DecouplingMode::band)
        return {};
    auto const& b = spec.get<DecouplingMode::band>();
    return {.band = b.band < 0 ? model_band : b.band, .edge = b.edge};
}
} // namespace plamn

#endif /*PLAMN_SIMULATOR_DECOUPLING_HPP*/
