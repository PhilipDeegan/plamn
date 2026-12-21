#ifndef PLAMN_INPUT_FROM_DICT_HPP
#define PLAMN_INPUT_FROM_DICT_HPP

#include "plamn/initializer/data_provider.hpp"

#include "plamn/input/dict/amr.hpp"
#include "plamn/input/dict/electrons.hpp"
#include "plamn/input/dict/external_field.hpp"
#include "plamn/input/dict/grid.hpp"
#include "plamn/input/dict/ohm.hpp"
#include "plamn/input/dict/population.hpp"
#include "plamn/input/dict/reader.hpp"
#include "plamn/input/dict/time_stepper.hpp"
#include "plamn/input/ohm.hpp"
#include "plamn/input/population.hpp"
#include "plamn/input/simulation.hpp"
#include "plamn/input/time_stepper.hpp"

#include "damn/input/amr.hpp"
#include "damn/input/grid.hpp"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

// a simulation input read from the dict a Python input fills: each DAO by its reader
//  (input/dict/*.hpp); r.unread() after, the dict's leaves the schema does not cover yet
namespace plamn::input
{

Simulation from_dict(dict::Reader& r);
Simulation from_dict(initializer::Dict const& root);

} // namespace plamn::input


namespace plamn::input
{

inline Simulation from_dict(dict::Reader& r)
{
    std::string const s = dict::simulation;
    Simulation sim;
    sim.name                 = r.maybe<std::string>(s + "name").value_or(sim.name);
    auto const dim           = static_cast<std::size_t>(r.need<int>(s + "dimension"));
    sim.interp_order         = r.maybe<int>(s + "interp_order").value_or(sim.interp_order);
    sim.refined_particle_nbr = r.maybe<int>(s + "refined_particle_nbr");
    sim.grid                 = dict::grid(r, dim);
    sim.time_stepper         = dict::time_stepper(r);
    sim.amr                  = dict::amr(r, dim);
    sim.max_mhd_level        = r.maybe<int>(s + "AMR/max_mhd_level").value_or(sim.max_mhd_level);
    sim.load_balancing       = dict::load_balancing(r);

    r.maybe<std::vector<std::string>>(s + "models");          // HybridModel: the module's
    r.maybe<std::string>(s + "algo/ion_updater/pusher/name"); // one hybrid pusher: no choice
    sim.ohm = dict::ohm(r);

    sim.ions = dict::ions(r);
    for (auto const* name : {"electromag/name", "electromag/electric/name",
                             "electromag/magnetic/name"}) // EM, E, B: the model's names
        r.maybe<std::string>(s + name);
    for (std::size_t c = 0; c < 3; ++c)
        sim.electromag.magnetic[c] = r.profile(s + "electromag/magnetic/initializer/"
                                               + std::string(1, "xyz"[c]) + "_component");
    sim.external_field = dict::external_field(r, dim);
    sim.electrons      = dict::electrons(r);
    return sim;
}

inline Simulation from_dict(initializer::Dict const& root)
{
    dict::Reader r{root};
    return from_dict(r);
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_FROM_DICT_HPP */
