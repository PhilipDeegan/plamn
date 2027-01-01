#ifndef PLAMN_INPUT_SIMULATION_HPP
#define PLAMN_INPUT_SIMULATION_HPP

#include "plamn/core/data/ions/particle_initializers/maxwellian_spec.hpp"

#include "plamn/input/boundaries.hpp"
#include "plamn/input/coupling.hpp"
#include "plamn/input/decoupling.hpp"
#include "plamn/input/def.hpp"
#include "plamn/input/diagnostics.hpp"
#include "plamn/input/electrons.hpp"
#include "plamn/input/execution.hpp"
#include "plamn/input/external_field.hpp"
#include "plamn/input/fully_kinetic.hpp"
#include "plamn/input/log.hpp"
#include "plamn/input/mhd.hpp"
#include "plamn/input/models.hpp"
#include "plamn/input/ohm.hpp"
#include "plamn/input/population.hpp"
#include "plamn/input/regrid.hpp"
#include "plamn/input/restarts.hpp"
#include "plamn/input/time_stepper.hpp"

#include "damn/input/amr.hpp"
#include "damn/input/grid.hpp"

#include "mkn/kul/dao.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

// a simulation as input (doc/input.md): the DAOs a C++, YAML, dict (input/from_dict.hpp) or
//  Python input fills, their defaults and checks; resolved() sets what is derived
namespace plamn::input
{


// AMR/loadbalancing: level 0's rebalances, registered (none: on if level 0 is hybrid, with these
//  defaults); registered, off with no cadence: automatic, next_rebalance 0; else every 0
struct LoadBalancing
{
    std::string mode                   = "nppc";
    double tolerance                   = 0.05;
    bool automatic                     = true;
    std::size_t next_rebalance         = 200;
    std::size_t max_next_rebalance     = 1000;
    std::size_t next_rebalance_backoff = 2;
    std::size_t every                  = 0;
    bool on_init                       = true;

    bool rebalances() const { return automatic ? next_rebalance > 0 : every > 0; }

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"mode", self.mode},
                          dao::kv{"tolerance", self.tolerance},
                          dao::kv{"auto", self.automatic},
                          dao::kv{"next_rebalance", self.next_rebalance},
                          dao::kv{"max_next_rebalance", self.max_next_rebalance},
                          dao::kv{"next_rebalance_backoff_multiplier", self.next_rebalance_backoff},
                          dao::kv{"every", self.every},
                          dao::kv{"on_init", self.on_init}};
    }
};

// how a level's patches get their ranks, rebalancing or not (partition levels, keep, finest or
//  aligned; spill and near_band -1: their defaults), and a line per level's decomposition every
//  so many steps into log (empty: off)
struct Decomposition
{
    std::string partition = "levels";
    double spill          = -1;
    int near_band         = -1;
    std::string log{};
    int every = 0;

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"partition", self.partition}, dao::kv{"spill", self.spill},
                          dao::kv{"near_band", self.near_band}, dao::kv{"log", self.log},
                          dao::kv{"every", self.every}};
    }
};

struct Electromag
{
    std::array<Profile, 3> magnetic{};
};

// the MHD levels' initial state, primitive (the model takes it to conservative); every profile
//  given if a level is MHD
struct MhdState
{
    Profile density{}, pressure{};
    std::array<Profile, 3> velocity{}, magnetic{};
};

void check(MhdState const& state);

inline void check(MhdState const& state)
{
    auto const given = [](auto const& ps) {
        return std::ranges::all_of(ps, [](auto const& p) { return static_cast<bool>(p); });
    };
    if (!state.density or !state.pressure or !given(state.velocity) or !given(state.magnetic))
        detail::fail("mhd_state: density, velocity, magnetic and pressure, each component");
}


struct Simulation
{
    std::string name = "simulation_test";
    Log log          = Log::cli; // where std::cout goes
    int interp_order = 1;
    std::optional<int> refined_particle_nbr{}; // the first valid for dimension and interp_order
    damn::input::Grid grid{};
    Boundaries boundaries{}; // the grid's physical boundaries
    damn::input::Amr amr{};
    TimeStepper time_stepper{};
    std::vector<Model> models{};                 // none: the build's
    std::optional<int> max_mhd_level{};          // input/models.hpp: mhd_levels
    std::optional<Mhd> mhd{};                    // MHD levels need it
    std::optional<FullyKinetic> fully_kinetic{}; // the fully kinetic model's, with it alone
    Coupling coupling{};                         // a hybrid level over an MHD level
    Decoupling decoupling = Decoupling::of<DecouplingMode::none>();
    std::optional<LoadBalancing> load_balancing{}; // none: not registered, the default
    Decomposition decomposition{};
    Regrid regrid{};
    // a finer level's steps per coarser step; none: the refinement ratio squared (dt ~ dx^2)
    std::optional<int> time_ratio{};
    // the totals under a finer level the finer one's at initialization; false: each level's own
    //  deposit until the first synchronization (the other code's, etc/compare/phare)
    bool init_sync = true;
    Execution execution{}; // how it runs: threads, tiles, clusters, work mode
    Diagnostics diagnostics{};
    Restarts restarts{};
    Ohm ohm{};
    std::vector<Population> ions{};
    Electromag electromag{};
    MhdState mhd_state{}; // MHD levels'
    std::optional<ExternalField> external_field{};
    Electrons electrons = Electrons::of<Closure::isothermal>();

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"name", self.name},
                          dao::kv{"interp_order", self.interp_order},
                          dao::kv{"refined_particle_nbr", self.refined_particle_nbr},
                          dao::kv{"grid", self.grid, dao::required},
                          dao::kv{"boundaries", self.boundaries},
                          dao::kv{"amr", self.amr},
                          dao::kv{"time_stepper", self.time_stepper, dao::required},
                          dao::kv{"models", self.models},
                          dao::kv{"max_mhd_level", self.max_mhd_level},
                          dao::kv{"mhd", self.mhd},
                          dao::kv{"fully_kinetic", self.fully_kinetic},
                          dao::kv{"coupling", self.coupling},
                          dao::kv{"decoupling", self.decoupling},
                          dao::kv{"load_balancing", self.load_balancing},
                          dao::kv{"decomposition", self.decomposition},
                          dao::kv{"regrid", self.regrid},
                          dao::kv{"time_ratio", self.time_ratio},
                          dao::kv{"init_sync", self.init_sync},
                          dao::kv{"execution", self.execution},
                          dao::kv{"diagnostics", self.diagnostics},
                          dao::kv{"restarts", self.restarts},
                          dao::kv{"ohm", self.ohm},
                          dao::kv{"ions", self.ions},
                          dao::kv{"external_field", self.external_field},
                          dao::kv{"electrons", self.electrons},
                          dao::kv{"log", self.log}};
    }
};

// sim with every derived member set (grid, AMR, time steps, refined_particle_nbr, load balancing)
//  and checked. mhd_alone: the build has MHD and no hybrid (its levels' default when sim names no
//  models), as from_dict's
Simulation resolved(Simulation sim, bool mhd_alone = false);

} // namespace plamn::input


namespace plamn::input::detail
{

// per dimension, per interp order: the refined particle numbers a split may give, the first
//  the default
inline std::vector<int> const& refined_particle_nbrs(std::size_t const dim, int const interp)
{
    static std::array<std::array<std::vector<int>, 3>, 3> const valid{{
        {{{2, 3}, {2, 3, 4}, {2, 3, 4, 5}}},
        {{{4, 5, 8, 9}, {4, 5, 8, 9, 16}, {4, 5, 8, 9, 25}}},
        {{{6, 7, 8, 9, 12, 13, 14, 15, 18, 19, 20, 21, 26, 27},
          {6, 7, 8, 9, 12, 13, 14, 15, 18, 19, 20, 21, 26, 27, 64},
          {6, 7, 8, 9, 12, 13, 14, 15, 18, 19, 20, 21, 26, 27, 125}}},
    }};
    return valid[dim - 1][static_cast<std::size_t>(interp - 1)];
}

} // namespace plamn::input::detail


namespace plamn::input
{

inline Simulation resolved(Simulation sim, bool const mhd_alone)
{
    sim.grid              = damn::input::resolved(sim.grid);
    std::size_t const dim = sim.grid.dimension();
    check(sim.boundaries, sim.grid);
    check(sim.execution);
    check(sim.diagnostics);
    check(sim.restarts);
    if (sim.fully_kinetic)
        check(*sim.fully_kinetic);
    if (sim.time_ratio and *sim.time_ratio < 1)
        detail::fail("time_ratio: a finer level's steps a coarser one's, 1 or above");
    if (sim.interp_order < 1 or sim.interp_order > 3)
        detail::fail("interp_order must be 1, 2 or 3");
    sim.amr = damn::input::resolved(sim.amr, sim.grid);
    if (sim.interp_order == 1)
        for (auto const s : sim.amr.smallest_patch_size)
            if (s == 4 or s == 5) // a hybrid level's ghost layout
                detail::fail("smallest_patch_size cannot be 4 or 5 in interp 1");

    auto const& valid = detail::refined_particle_nbrs(dim, sim.interp_order);
    if (!sim.refined_particle_nbr)
        sim.refined_particle_nbr = valid.front();
    if (std::find(valid.begin(), valid.end(), *sim.refined_particle_nbr) == valid.end())
        detail::fail("refined_particle_nbr " + std::to_string(*sim.refined_particle_nbr)
                     + " is not one for this dimension and interp_order");

    check(sim.time_stepper);
    check(sim.regrid, dim);
    // without models the build's (mhd_alone): MHD alone, every level by default. The MHD options
    //  and state only
    //  if a level is MHD: a hybrid only run ignores them, as the setup does; the state not for a
    //  restart, whose levels come from its file
    if (mhd_levels(sim.models, sim.max_mhd_level, sim.amr.max_nbr_levels, mhd_alone) > 0)
    {
        if (!sim.mhd)
            detail::fail("MHD levels need an mhd input");
        check(*sim.mhd);
        if (sim.restarts.load_path.empty())
            check(sim.mhd_state);
    }
    check(sim.coupling);
    check(sim.decoupling);

    if (sim.ohm.resistivity < 0 or sim.ohm.hyper_resistivity < 0)
        detail::fail("resistivities must be >= 0");

    if (sim.ions.empty())
        detail::fail("no ion population");
    for (auto const& pop : sim.ions)
    {
        std::string const where = "ions " + pop.name + ": ";
        if (pop.name.empty())
            detail::fail("an ion population without a name");
        if (!pop.density)
            detail::fail(where + "no density");
        for (auto const& p : pop.bulk_velocity)
            if (!p)
                detail::fail(where + "no bulk velocity");
        for (auto const& p : pop.thermal_velocity)
            if (!p)
                detail::fail(where + "no thermal velocity");
        if (pop.nbr_part_per_cell < 1)
            detail::fail(where + "nbr_part_per_cell must be >= 1");
        if (pop.mass <= 0)
            detail::fail(where + "mass must be > 0");
        bool const along_b = pop.basis == core::Basis::Magnetic;
        for (auto const& p : pop.magnetic)
            if (static_cast<bool>(p) != along_b)
                detail::fail(where + "the magnetic basis, and only it, needs magnetic profiles");
    }
    for (auto const& b : sim.electromag.magnetic)
        if (!b)
            detail::fail("electromag: no magnetic field");
    if (sim.external_field)
        check(*sim.external_field, dim);
    return sim;
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_SIMULATION_HPP */
