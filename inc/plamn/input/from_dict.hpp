#ifndef PLAMN_INPUT_FROM_DICT_HPP
#define PLAMN_INPUT_FROM_DICT_HPP

#include "plamn/initializer/data_provider.hpp"

#include "plamn/input/boundaries.hpp"
#include "plamn/input/coupling.hpp"
#include "plamn/input/def.hpp"
#include "plamn/input/diagnostics.hpp"
#include "plamn/input/dict/amr.hpp"
#include "plamn/input/dict/boundaries.hpp"
#include "plamn/input/dict/coupling.hpp"
#include "plamn/input/dict/electrons.hpp"
#include "plamn/input/dict/execution.hpp"
#include "plamn/input/dict/external_field.hpp"
#include "plamn/input/dict/fully_kinetic.hpp"
#include "plamn/input/dict/grid.hpp"
#include "plamn/input/dict/mhd.hpp"
#include "plamn/input/dict/models.hpp"
#include "plamn/input/dict/ohm.hpp"
#include "plamn/input/dict/output.hpp"
#include "plamn/input/dict/population.hpp"
#include "plamn/input/dict/reader.hpp"
#include "plamn/input/dict/time_stepper.hpp"
#include "plamn/input/execution.hpp"
#include "plamn/input/fully_kinetic.hpp"
#include "plamn/input/mhd.hpp"
#include "plamn/input/models.hpp"
#include "plamn/input/ohm.hpp"
#include "plamn/input/population.hpp"
#include "plamn/input/regrid.hpp"
#include "plamn/input/restarts.hpp"
#include "plamn/input/simulation.hpp"
#include "plamn/input/time_stepper.hpp"

#include "damn/input/amr.hpp"
#include "damn/input/grid.hpp"

#include "mkn/kul/dao.hpp"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <ranges>
#include <string>
#include <vector>

// a simulation input read from the dict a Python input fills: each DAO by its reader
//  (input/dict/*.hpp); r.unread() after, the dict's leaves the schema does not cover yet
namespace plamn::input
{
// dimension: a simulator's, compiled for one, used if the dict gives none (one it gives must
//  match). mhd_alone: a simulator's build has MHD and no hybrid (its levels' default when the
//  dict names no models); unknown: either. algo's MHD options are read only if a level may be MHD
Simulation from_dict(dict::Reader& r, std::optional<std::size_t> dimension = {},
                     std::optional<bool> mhd_alone = {});
Simulation from_dict(initializer::Dict const& root, std::optional<std::size_t> dimension = {},
                     std::optional<bool> mhd_alone = {});

inline Simulation from_dict(dict::Reader& r, std::optional<std::size_t> const dimension,
                            std::optional<bool> const mhd_alone)
{
    std::string const s = dict::simulation;
    Simulation sim;
    sim.name = r.maybe<std::string>(s + "name").value_or(sim.name);
    if (auto const log = r.maybe<std::string>(s + "log")) // plamn's Python: log_to_file
        mkn::kul::dao::parse(*log, sim.log, s + "log");
    sim.time_ratio   = r.maybe<int>(s + "time_ratio");
    sim.init_sync    = r.maybe<bool>(s + "init_sync").value_or(sim.init_sync);
    auto const given = r.maybe<int>(s + "dimension");
    if (!given and !dimension)
        detail::fail("simulation/dimension: required");
    auto const in_range = [](auto const d) { return d >= 1 and d <= 3; };
    if ((given and !in_range(*given)) or (dimension and !in_range(*dimension)))
        detail::fail("simulation/dimension: 1, 2 or 3"); // before a reader indexes "xyz" by it
    if (given and dimension and std::cmp_not_equal(*given, *dimension))
        detail::fail("simulation/dimension: " + std::to_string(*given) + ", not the simulator's "
                     + std::to_string(*dimension));
    auto const dim           = given ? static_cast<std::size_t>(*given) : *dimension;
    sim.interp_order         = r.maybe<int>(s + "interp_order").value_or(sim.interp_order);
    sim.refined_particle_nbr = r.maybe<int>(s + "refined_particle_nbr");
    sim.grid                 = dict::grid(r, dim);
    sim.boundaries           = dict::boundaries(r);
    sim.execution            = dict::execution(r);
    sim.diagnostics          = dict::diagnostics(r);
    sim.restarts             = dict::restarts(r);
    sim.time_stepper         = dict::time_stepper(r);
    sim.amr                  = dict::amr(r, dim);
    sim.models               = dict::models(r);
    sim.max_mhd_level        = r.maybe<int>(s + "AMR/max_mhd_level");
    sim.fully_kinetic        = dict::fully_kinetic(r);
    if (sim.fully_kinetic.has_value()
        != (std::ranges::find(sim.models, Model::fully_kinetic) != sim.models.end()))
        detail::fail("simulation/fully_kinetic: with the FullyKineticModel alone");
    if (mhd_possible(sim.models, sim.max_mhd_level, mhd_alone))
    {
        sim.mhd       = dict::mhd(r);
        sim.mhd_state = dict::mhd_state(r);
    }
    sim.coupling       = dict::coupling(r);
    sim.decoupling     = dict::decoupling(r);
    sim.load_balancing = dict::load_balancing(r);
    sim.decomposition  = dict::decomposition(r);
    sim.regrid         = dict::regrid(r);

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

inline Simulation from_dict(initializer::Dict const& root,
                            std::optional<std::size_t> const dimension,
                            std::optional<bool> const mhd_alone)
{
    dict::Reader r{root};
    return from_dict(r, dimension, mhd_alone);
}
} // namespace plamn::input

#endif /* PLAMN_INPUT_FROM_DICT_HPP */
