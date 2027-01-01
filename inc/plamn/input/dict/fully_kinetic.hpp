#ifndef PLAMN_INPUT_DICT_FULLY_KINETIC_HPP
#define PLAMN_INPUT_DICT_FULLY_KINETIC_HPP

#include "plamn/input/dict/reader.hpp"
#include "plamn/input/fully_kinetic.hpp"

#include <optional>
#include <string>

// the fully kinetic model's input from simulation/ (input/dict/reader.hpp)
namespace plamn::input::dict
{
// none without simulation/fully_kinetic, its other keys then unread (Reader::unread)
std::optional<FullyKinetic> fully_kinetic(Reader& r);

inline std::optional<FullyKinetic> fully_kinetic(Reader& r)
{
    if (!r.maybe<bool>(simulation + "fully_kinetic").value_or(false))
        return std::nullopt;
    FullyKinetic fk;
    fk.c_over_va = r.maybe<double>(simulation + "c_over_va").value_or(fk.c_over_va);
    fk.current_filter_passes
        = r.maybe<int>(simulation + "current_filter_passes").value_or(fk.current_filter_passes);
    fk.divergence_cleaning
        = r.maybe<double>(simulation + "divergence_cleaning").value_or(fk.divergence_cleaning);
    fk.boundary_cleaning_mask
        = r.maybe<bool>(simulation + "boundary_cleaning_mask").value_or(fk.boundary_cleaning_mask);
    check(fk);
    return fk;
}

} // namespace plamn::input::dict

#endif /* PLAMN_INPUT_DICT_FULLY_KINETIC_HPP */
