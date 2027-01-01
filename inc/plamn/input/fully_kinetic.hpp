#ifndef PLAMN_INPUT_FULLY_KINETIC_HPP
#define PLAMN_INPUT_FULLY_KINETIC_HPP

#include "plamn/input/def.hpp"

#include "mkn/kul/dao.hpp"

#include <cmath>
#include <string>
#include <tuple>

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

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"c_over_va", self.c_over_va},
                          dao::kv{"current_filter_passes", self.current_filter_passes},
                          dao::kv{"divergence_cleaning", self.divergence_cleaning},
                          dao::kv{"boundary_cleaning_mask", self.boundary_cleaning_mask}};
    }
};

void check(FullyKinetic const& fk);

inline void check(FullyKinetic const& fk)
{
    if (!(std::isfinite(fk.c_over_va) and fk.c_over_va > 0))
        detail::fail("c_over_va: " + std::to_string(fk.c_over_va) + ", not finite above 0");
    if (fk.current_filter_passes < 0)
        detail::fail("current_filter_passes: below 0");
    if (!(fk.divergence_cleaning >= 0 and fk.divergence_cleaning < 1))
        detail::fail("divergence_cleaning: " + std::to_string(fk.divergence_cleaning)
                     + " outside [0, 1)");
    if (fk.boundary_cleaning_mask)
        detail::fail("boundary_cleaning_mask: refinement only, the model is on one level");
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_FULLY_KINETIC_HPP */
