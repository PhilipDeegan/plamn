#ifndef PLAMN_SIMULATOR_SIMULATOR_COMPUTED_HPP
#define PLAMN_SIMULATOR_SIMULATOR_COMPUTED_HPP

// plamn::Simulator: computed quantities, the models'; compute is collective if key sums borders
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

#include "plamn/solver/hybrid/compute.hpp"

#include "plamn/simulator/simulator.hpp" // IWYU pragma: keep (the class)

#include <cstddef>
#include <string>

namespace plamn
{
template<auto opts>
bool Simulator<opts>::is_computed(std::string const& key) const
{
    return models_.hybrid.computed.contains(key);
}

template<auto opts>
auto Simulator<opts>::computed(auto& patch, std::string const& key)
{
    return solver::hybrid::computed_grids(models_.hybrid, patch, key);
}

template<auto opts>
void Simulator<opts>::compute(std::size_t const ln, std::string const& key)
{
    solver::hybrid::compute(models_.hybrid, level_services_(ln), key);
}

} // namespace plamn

#endif // PLAMN_SIMULATOR_SIMULATOR_COMPUTED_HPP
