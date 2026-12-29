#ifndef PLAMN_INPUT_FULLY_KINETIC_HPP
#define PLAMN_INPUT_FULLY_KINETIC_HPP

#include "plamn/input/def.hpp"

#include <string>

// the fully kinetic model's input (doc/input.md): every species particles, electrons included,
//  E from Ampere-Maxwell
namespace plamn::input
{

struct FullyKinetic
{
    double c_over_va            = 1;     // the light speed in Alfven speeds: c^2 in Ampere-Maxwell
    int current_filter_passes   = 0;     // binomial passes on J (and rho) each step
    double divergence_cleaning  = 0;     // Marder's d in units of its stability limit; 0: none
    bool boundary_cleaning_mask = false; // refinement only: refused on one level
};

void check(FullyKinetic const& fk);

inline void check(FullyKinetic const& fk)
{
    if (!(fk.c_over_va > 0))
        detail::fail("c_over_va: " + std::to_string(fk.c_over_va) + ", not above 0");
    if (fk.current_filter_passes < 0)
        detail::fail("current_filter_passes: below 0");
    if (fk.divergence_cleaning < 0 or fk.divergence_cleaning >= 1)
        detail::fail("divergence_cleaning: " + std::to_string(fk.divergence_cleaning)
                     + " outside [0, 1)");
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_FULLY_KINETIC_HPP */
