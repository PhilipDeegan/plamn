#ifndef PLAMN_INPUT_DICT_POPULATION_HPP
#define PLAMN_INPUT_DICT_POPULATION_HPP

#include "plamn/core/data/ions/particle_initializers/maxwellian_spec.hpp"

#include "plamn/input/dict/reader.hpp"
#include "plamn/input/population.hpp"

#include "mkn/kul/dao.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

// ion populations from simulation/ions (input/dict/reader.hpp)
namespace plamn::input::dict
{

// path: a population's node (simulation/ions/pop<i>/), its particle_initializer a maxwellian
inline Population population(Reader& r, std::string const& path)
{
    auto const pi = path + "particle_initializer/";
    if (r.need<std::string>(pi + "name") != "maxwellian")
        throw std::runtime_error("plamn::input: " + pi + "name: maxwellian, the only one");
    Population pop{.name = r.need<std::string>(path + "name")};
    pop.mass              = r.maybe<double>(path + "mass").value_or(pop.mass);
    pop.charge            = r.maybe<double>(pi + "charge").value_or(pop.charge);
    pop.nbr_part_per_cell = r.maybe<int>(pi + "nbr_part_per_cell").value_or(pop.nbr_part_per_cell);
    pop.density           = r.profile(pi + "density");
    for (std::size_t c = 0; c < 3; ++c)
    {
        std::string const xyz(1, "xyz"[c]);
        pop.bulk_velocity[c]    = r.profile(pi + "bulk_velocity_" + xyz);
        pop.thermal_velocity[c] = r.profile(pi + "thermal_velocity_" + xyz);
    }
    pop.seed            = r.maybe<std::optional<std::size_t>>(pi + "init/seed").value_or(pop.seed);
    pop.density_cut_off = r.maybe<double>(pi + "density_cut_off").value_or(pop.density_cut_off);
    pop.density_background
        = r.maybe<double>(pi + "density_background").value_or(pop.density_background);
    if (auto const draws = r.maybe<std::string>(pi + "draws"))
        mkn::kul::dao::parse(*draws, pop.draws, pi + "draws");
    if (auto const basis = r.maybe<std::string>(pi + "basis"))
        mkn::kul::dao::parse(*basis, pop.basis, pi + "basis");
    if (pop.basis == core::Basis::Magnetic)
        for (std::size_t c = 0; c < 3; ++c)
            pop.magnetic[c] = r.profile(pi + "magnetic_" + std::string(1, "xyz"[c]));
    return pop;
}

// every population: none in an MHD only simulation
inline std::vector<Population> ions(Reader& r)
{
    auto const ions = simulation + "ions/";
    std::vector<Population> pops;
    for (std::size_t i = 0, n = r.maybe<std::size_t>(ions + "nbrPopulations").value_or(0); i < n;
         ++i)
        pops.push_back(population(r, ions + "pop" + std::to_string(i) + "/"));
    return pops;
}

} // namespace plamn::input::dict

#endif /* PLAMN_INPUT_DICT_POPULATION_HPP */
