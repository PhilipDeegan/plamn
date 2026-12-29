#ifndef PLAMN_INPUT_POPULATION_HPP
#define PLAMN_INPUT_POPULATION_HPP

#include "plamn/initializer/data_provider.hpp"

#include "plamn/core/data/ions/particle_initializers/maxwellian_spec.hpp"

#include "mkn/kul/dao.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

// an ion population as input (doc/input.md): what Ions / IonPopulation and the particle
//  initializers are built from
template<>
struct mkn::kul::dao::names<plamn::core::Basis>
{
    static constexpr std::string_view of[] = {"magnetic", "cartesian"};
};
template<>
struct mkn::kul::dao::names<plamn::core::MaxwellianDraws>
{
    static constexpr std::string_view of[] = {"stream", "counter"};
};


namespace plamn::input
{

// what initializes a quantity: a function of the coordinates, x[, y[, z]]
struct Profile
{
    initializer::InitFunction function{};
    bool python = false; // a python callable: called holding the GIL

    explicit operator bool() const { return static_cast<bool>(function); }
};

// an ion population drawn from a maxwellian
struct Population
{
    std::string name{};
    double mass = 1, charge = 1;
    int nbr_part_per_cell = 100;
    Profile density{};
    std::array<Profile, 3> bulk_velocity{}, thermal_velocity{};
    std::optional<std::size_t> seed{}; // unseeded: other particles each run
    double density_cut_off      = 1e-16;
    double density_background   = 0;
    core::MaxwellianDraws draws = core::MaxwellianDraws::stream;
    core::Basis basis           = core::Basis::Cartesian;
    std::array<Profile, 3> magnetic{}; // the magnetic basis's: the field it is drawn along

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"name", self.name, dao::required},
                          dao::kv{"mass", self.mass},
                          dao::kv{"charge", self.charge},
                          dao::kv{"nbr_part_per_cell", self.nbr_part_per_cell},
                          dao::kv{"seed", self.seed},
                          dao::kv{"density_cut_off", self.density_cut_off},
                          dao::kv{"density_background", self.density_background},
                          dao::kv{"draws", self.draws},
                          dao::kv{"basis", self.basis}};
    }
};

// any of profiles a python callable: called on one thread at a time, holding the GIL
bool python(std::span<Profile const> profiles);
bool python(Population const& pop);

inline bool python(std::span<Profile const> const profiles)
{
    return std::ranges::any_of(profiles, &Profile::python);
}

inline bool python(Population const& pop)
{
    return pop.density.python or python(pop.bulk_velocity) or python(pop.thermal_velocity)
           or (pop.basis == core::Basis::Magnetic and python(pop.magnetic));
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_POPULATION_HPP */
