#ifndef PLAMN_SIMULATOR_SIMULATOR_SETUP_HPP
#define PLAMN_SIMULATOR_SIMULATOR_SETUP_HPP

// plamn::Simulator: the input: hierarchy, refinement, tagging, load balancing, resources
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

#include "plamn/core/data/electrons/closures.hpp"
#include "plamn/core/numerics/ohm/ohm.hpp"
#include "plamn/core/tuning.hpp"

#include "plamn/amr/tagging.hpp"

#include "plamn/solver/fully_kinetic/level_steps.hpp"
#include "plamn/solver/fully_kinetic/model.hpp"
#include "plamn/solver/fully_kinetic/moments.hpp"
#include "plamn/solver/hybrid/computed.hpp"
#include "plamn/solver/mhd/level.hpp"
#include "plamn/solver/mhd/model.hpp"
#include "plamn/solver/work_timeline.hpp"

#include "plamn/input/decoupling.hpp"
#include "plamn/input/diagnostics.hpp"
#include "plamn/input/mhd.hpp"
#include "plamn/input/population.hpp"
#include "plamn/input/regrid.hpp"
#include "plamn/input/restarts.hpp"
#include "plamn/input/simulation.hpp"
#include "plamn/input/time_stepper.hpp"
#include "plamn/load_balancer/load_balancer.hpp"
#include "plamn/restarts/restarts.hpp"
#include "plamn/timestepper/timestepper.hpp"

#include "plamn/simulator/coupling_spec.hpp"
#include "plamn/simulator/simulator.hpp" // IWYU pragma: keep (the class)
#include "plamn/simulator/work_mode.hpp"

#include "damn/amr/cartesian/patch_shape.hpp"
#include "damn/amr/neighbours.hpp"
#include "damn/amr/topology.hpp"
#include "damn/comm/comm.hpp"
#include "damn/core/data/grid/tensorfield.hpp"
#include "damn/core/exec/executor.hpp"
#include "damn/core/exec/fan_out.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/exec/work_graph.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/overloads.hpp"
#include "damn/input/amr.hpp"
#include "damn/input/grid.hpp"
#include "damn/mpi/decomposition_log.hpp"
#include "damn/mpi/scope_timing.hpp"
#include "damn/mpi/topology.hpp"

#include "mkn/kul/dao/one_of.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

namespace plamn::detail
{
// fan_out's route: the live simulators' (this module's), each owner's in the order installed,
//  the newest the one in use. Removing an owner's puts back the newest left (none: none), never a
//  route of a simulator gone (its executor with it)
inline void install_fan_out(void const* owner, damn::core::FanOutTo const& route);
inline void remove_fan_out(void const* owner);
// fan_out on damn's pools, in order while scope timing is on (one thread a rank), checked each
//  time: another simulator may start it after this one's setup
inline void fan_out_on_pools(std::size_t n, damn::core::FanOutTask task);
} // namespace plamn::detail

namespace plamn
{
template<auto opts>
Simulator<opts>::FanOutInstalled::~FanOutInstalled()
{
    detail::remove_fan_out(this);
}

template<auto opts>
void Simulator<opts>::FanOutInstalled::install(damn::core::FanOutTo const& route)
{
    detail::install_fan_out(this, route);
}

template<auto opts>
void Simulator<opts>::setup_()
{
    // the ranks, if MPI is running (plamn starts it with pyphare's startMPI)
    bool const mpi_on = damn::comm::initialized() and !damn::comm::finalized();
    if (mpi_on)
    {
        hierarchy_.rank    = damn::comm::rank();
        hierarchy_.n_ranks = damn::comm::size();
    }
    hierarchy_.topology = hierarchy_.n_ranks > 1 ? damn::mpi::topology() : damn::amr::single_node();

    // the input refused before process-wide state is taken. The MHD options only if a level
    //  is MHD: a hybrid only run ignores them
    input::check(input_.coupling);
    input::check(input_.decoupling);
    input::check(input_.regrid, dimension);
    input::check(input_.execution);
    input::check(input_.diagnostics);
    input::check(input_.restarts);
    if (input_.time_ratio and *input_.time_ratio < 1)
        throw std::runtime_error(
            "plamn: time_ratio, a finer level's steps a coarser one's, 1 or above");
    auto const grid = damn::input::resolved(input_.grid);
    auto const amr  = damn::input::resolved(input_.amr, grid);
    models_.set_levels(input_, amr.max_nbr_levels);
    if (models_.has_mhd_levels())
    {
        if (!input_.mhd)
            throw std::runtime_error("plamn: MHD levels without an MHD input (simulation/"
                                     "algo/time_integrator_type)");
        input::check(*input_.mhd);
        if (input_.restarts.load_path.empty()) // a restart's state from its file
            input::check(input_.mhd_state);
    }

    // a performance opt in, an environment variable: the timers change no result
    if (mpi_on and damn::mpi::env_flag("PLAMN_SCOPE_TIMING") and !damn::mpi::scope_timing_active())
    {
        std::error_code ec; // every rank's, written when the simulator goes: no rank 0 first
        std::filesystem::create_directories(std::filesystem::path{timings_prefix}.parent_path(),
                                            ec);
        damn::mpi::start_scope_timing(timings_prefix);
        timing_ = true;
    }

    core::tuning() = input_.execution.tuning; // process wide, before any patch

    // damn's thread pools (process wide): the input's threading. A pool works a patch, its
    //  threads the patch's tiles; reconfigured only when it differs. The work graphs' workers (a
    //  level's patches at once: damn::core::WorkGraph) as many threads in all, the calling thread
    //  one
    {
        auto const pools   = input_.execution.threading.pools;
        auto const threads = input_.execution.threading.threads_per_pool;
        using Pool         = damn::core::ThreadPool;
        if (pools != Pool::n_pools or threads != Pool::threads_per_pool
            or !Pool::INSTANCE().running()) // a reset stopped them
            Pool::INSTANCE().configure(pools, threads);
        auto& graph_workers = damn::core::GraphWorkers::INSTANCE();
        if (auto const workers = pools * threads - 1; workers + 1 != graph_workers.all())
            damn::core::init_graph(workers);
    }

    stepper_.set(timestepper::spec_from(input_.time_stepper));
    cfl_ = timestepper::cfl_from(input_.time_stepper);
    if (input_.external_field)
        external_field_.emplace(*input_.external_field);

    // the hierarchy: level 0 cells from 0, chopped into the largest patch size
    std::array<int, dimension> cells{};
    for (std::size_t i = 0; i < dimension; ++i)
    {
        cells[i]                         = grid.cells[i];
        hierarchy_.boxes.dx[i]           = grid.dl[i];
        hierarchy_.boxes.periodic[i]     = grid.periodic[i];
        hierarchy_.boxes.domain.lower[i] = 0;
        hierarchy_.boxes.domain.upper[i] = cells[i] - 1;
        domainBox_.push_back(cells[i] - 1);
        cellWidth_.push_back(hierarchy_.boxes.dx[i]);
    }
    shape_.tiling   = input_.execution.tiling;
    shape_.clusters = input_.execution.clusters;
    work_mode_      = input_.execution.work_mode;
    timeline_.dir   = input_.execution.timeline;
    cluster_steps_  = input_.execution.cluster_steps;
    work_groups_    = input_.execution.groups;
    lag_log_        = damn::mpi::env_flag("PLAMN_LAG_LOG");
    if (work_groups_.finer > 0)
    {
        // group 0 the finer levels', 1 level 0's; this thread drives them
        damn::core::WorkerGroup finer{.threads = work_groups_.finer, .nice = 0, .also = {}};
        damn::core::WorkerGroup coarse{.threads = work_groups_.coarse, .nice = 0, .also = {}};
        if (work_groups_.steal)
        {
            finer.also  = {1};
            coarse.also = {0};
        }
        std::vector<damn::core::WorkerGroup> groups{finer};
        if (work_groups_.coarse > 0)  // else level 0's in the finer's (a group without threads
            groups.push_back(coarse); //  would run its tasks on this thread)
        else
            groups[0].also = {};
        executor_ = std::make_unique<damn::core::Executor>(std::move(groups));
        // the inter-level transfers' patches (damn refine, coarsen) as its tasks
        fan_out_installed_.install(
            {.executor = executor_.get(),
             .group    = 0,
             .tasks    = 4 * (work_groups_.finer + work_groups_.coarse),
             .busy_ns  = timeline_.on() ? &solver::fan_out_busy_ns() : nullptr});
    }
    else if (auto const& t = input_.execution.threading;
             t.pools * t.threads_per_pool > 1 and !damn::mpi::scope_timing_active())
    { // no work groups: the same transfers' patches (refine, coarsen, copies, tagging) on the
      //  pools, as the patches' work is (per_patch_threaded: serial while scope timing too)
        fan_out_installed_.install(
            {.run = &detail::fan_out_on_pools, .tasks = 4 * t.pools * t.threads_per_pool});
    }
    timeline_.rank        = hierarchy_.rank;
    decoupling_           = input_.decoupling;
    regrid_mode_          = input_.regrid.mode;
    pretag_enabled_       = input_.regrid.pretag;
    hierarchy_.time_ratio = input_.time_ratio.value_or(0); // 0: by level
    { // a finer MHD level's coarser level is MHD too (MHD levels are the coarsest): without Hall
      //  it steps in r, as dt ~ dx; else r^2 (whistlers, dt ~ dx^2)
        bool const hall = input_.mhd and input_.mhd->hall;
        hierarchy_.time_ratio_powers.assign(static_cast<std::size_t>(amr.max_nbr_levels), 2);
        for (std::size_t ln = 1; ln < hierarchy_.time_ratio_powers.size(); ++ln)
            if (models_.is_mhd(ln) and !hall)
                hierarchy_.time_ratio_powers[ln] = 1;
    }
    // finer levels: the user's refinement boxes (cells of the coarser level), refined
    hierarchy_.boxes.max_levels = amr.max_nbr_levels;
    shape_.patches              = damn::amr::cartesian::patch_shape_from(amr, hierarchy_.boxes);
    coupling_spec_              = simulator::coupling::spec_from(input_.coupling);
    // a feedback's boundary meets no physical one for now: periodic domains only
    if (coupling_spec_.feedback != simulator::coupling::Feedback::none)
        for (std::size_t d = 0; d < dimension; ++d)
            if (!hierarchy_.boxes.periodic[d])
                throw std::runtime_error("plamn: AMR/coupling/feedback: periodic domains only "
                                         "for now (#238)");
    if constexpr (Models_t::mhd_on)
        if (models_.has_mhd_levels()) // a coupled build's hybrid only input has no MHD options
        {
            models_.mhd = solver::MHDModel<opts>::from(input_);
            register_mhd_resources_();
        }
    auto const box_of = [](damn::input::BoxInput const& in) {
        Box_t box;
        for (std::size_t i = 0; i < dimension; ++i)
        {
            box.lower[i] = in.lower[i];
            box.upper[i] = in.upper[i];
        }
        return box;
    };
    using damn::input::Refinement;
    if (hierarchy_.boxes.max_levels > 1 and amr.refinement.mode == Refinement::tagging)
    {
        auto const& tagging = amr.refinement.get<Refinement::tagging>();
        auto const& regrid  = input_.regrid; // hybrid levels: denoised by default
        tagging_.emplace(amr::tagging_from(
            tagging, regrid.hybrid_denoise.value_or(amr::default_denoise<dimension>)));
        if constexpr (Models_t::mhd_on)
            mhd_tagging_.emplace(amr::tagging_from(tagging, regrid.mhd_denoise.value_or(0)));
        clustering_.tag_buffer     = amr.tag_buffer;
        clustering_.nesting_buffer = std::max(1, amr.nesting_buffer.front());
        if (amr.clustering != damn::input::Clustering::tile)
            throw std::runtime_error("plamn Simulator: tile clustering only");
    }
    else if (hierarchy_.boxes.max_levels > 1)
        for (auto const& level : amr.refinement.get<Refinement::boxes>().levels)
        {
            auto& fine = refinement_boxes_.emplace_back();
            for (auto const& coarse : level)
                fine.push_back(damn::core::refine(box_of(coarse), hierarchy_.boxes.ratio));
        }

    // tag boxes supplied (e.g. pyphare's Tagger(sim).tag()): each level's boxes (L1, L2..., in
    //  their own level's cells), the levels made from them at initialization instead of from
    //  their coarser level's tags; each nested in its coarser level
    if (tagging_)
    {
        auto const& levels = amr.refinement.get<Refinement::tagging>().tag_boxes;
        for (int ln = 1; ln <= static_cast<int>(levels.size()); ++ln)
        {
            auto& boxes = supplied_tag_boxes_.emplace_back();
            for (auto const& box : levels[static_cast<std::size_t>(ln - 1)])
                boxes.push_back(box_of(box));
            auto const& coarser = ln == 1 ? std::vector<Box_t>{hierarchy_.boxes.domain}
                                          : supplied_tag_boxes_[ln - 2];
            for (auto const& fine : boxes)
            {
                std::vector<Box_t> outside{damn::core::coarsen(fine, hierarchy_.boxes.ratio)};
                for (auto const& c : coarser)
                {
                    std::vector<Box_t> rest;
                    for (auto const& o : outside)
                        for (auto const& r : o.remove(c))
                            rest.push_back(r);
                    outside = std::move(rest);
                }
                if (!outside.empty())
                    throw std::runtime_error("plamn Simulator: a supplied tag box of level "
                                             + std::to_string(ln)
                                             + " is not nested in its coarser level");
            }
        }
    }

    lb_ = load_balancer::LoadBalancer<dimension>::from(input_, !models_.is_mhd(0));

    if constexpr (Models_t::hybrid_on)
        if (models_.has_hybrid_levels()) // a coupled build's MHD only input has no ions, no Ohm
            setup_hybrid_();
    if constexpr (Models_t::fk_on)
        setup_fk_();
    restarts::setup(restarts_, input_.restarts);
    damn::mpi::open_log(lb_.log, hierarchy_);
}

template<auto opts>
void Simulator<opts>::setup_fk_()
{
    using Keys = solver::fully_kinetic::Keys;
    // E is staggered by dt/2: one dt throughout
    if (input_.time_stepper.steps.mode != input::TimeStepper::Mode::constant)
        throw std::runtime_error("plamn fully kinetic: a constant time step only");
    // no particle boundary conditions yet, and the deposit's segment would cross the boundary
    for (std::size_t d = 0; d < dimension; ++d)
        if (!hierarchy_.boxes.periodic[d])
            throw std::runtime_error("plamn fully kinetic: periodic domains only");
    auto& fk       = models_.fk;
    fk             = solver::FKModel<opts>::from(input_);
    auto const xyz = [](std::string const& name) {
        return damn::amr::same_names({name + "_x", name + "_y", name + "_z"});
    };
    fk.resources[Keys::E]      = xyz("EM_E");
    fk.resources[Keys::B]      = xyz("EM_B");
    fk.resources[Keys::B_half] = xyz("EMHalf_B");
    fk.resources[Keys::J]      = xyz("J");
    fk.resources[Keys::rho]    = damn::amr::same_names({"rho"});
    for (auto const& name : fk.population_names)
    {
        auto& moments = fk.resources[solver::fully_kinetic::moments_key];
        for (auto const& names :
             {xyz(name + "_flux"),
              damn::amr::same_names({name + "_particleDensity", name + "_chargeDensity"})})
            moments.insert(moments.end(), names.begin(), names.end());
    }
    std::vector<std::string> ions, electrons;
    for (auto const& pop : fk.species.ions)
        ions.push_back(pop.name);
    for (auto const& pop : fk.species.electrons)
        electrons.push_back(pop.name);
    fk.particle_routes.emplace(ions, electrons);
}

template<auto opts>
void Simulator<opts>::setup_hybrid_()
{
    models_.hybrid.ohm.emplace(core::OhmInfo::FROM(input_.ohm));
    models_.hybrid.electron_closure.emplace(core::hybrid::make_electron_closure(input_.electrons));
    register_resources_();
    solver::hybrid::setup_computed(models_.hybrid, [&](std::string const& key, auto const& names) {
        models_.hybrid.resources[key] = damn::amr::same_names(names);
    });
}

template<auto opts>
void Simulator<opts>::register_mhd_resources_()
{
    using Patch_t = solver::MHDModel<opts>::Patch_t;
    for (std::size_t s = 0; s < models_.mhd.n_states(); ++s)
    {
        std::vector<std::string> names{Patch_t::state_name("rho", s),
                                       Patch_t::state_name("Etot", s)};
        for (auto const* v : {"rhoV", "B"})
            for (auto const* c : {"_x", "_y", "_z"})
                names.push_back(Patch_t::state_name(v, s) + c);
        models_.mhd.resources[solver::mhd::state_key(s)] = damn::amr::same_names(names);
    }
    models_.mhd.resources["MHD_E"] = damn::amr::same_names({"E_x", "E_y", "E_z"});
    models_.mhd.resources["MHD_B"] = damn::amr::same_names(
        {Patch_t::state_name("B", 0) + "_x", Patch_t::state_name("B", 0) + "_y",
         Patch_t::state_name("B", 0) + "_z"}); // the advanced state's B (the root's max)
    // a reflux's step fluxes and E, their patch ghosts refilled after
    std::vector<std::string> reflux{"butcherE_x", "butcherE_y", "butcherE_z"};
    for (std::size_t d = 0; d < dimension; ++d)
    {
        std::string const x{"xyz"[d]};
        for (auto const* f : {"F_rho_butcher_", "F_Etot_butcher_"})
            reflux.push_back(f + x);
        for (auto const* c : {"_x", "_y", "_z"})
            reflux.push_back("F_rhoV_butcher_" + x + c);
    }
    models_.mhd.resources["MHDReflux"] = damn::amr::same_names(reflux);
}

// what moves between patches, named as for_each_resource(HybridPatch) names it
template<auto opts>
void Simulator<opts>::register_resources_()
{
    auto const components = [](std::string const& name) {
        return damn::amr::same_names({name + "_x", name + "_y", name + "_z"});
    };
    auto const add = [&](std::string const& key, std::vector<damn::amr::ResourcePair> const& r) {
        auto& resources = models_.hybrid.resources[key];
        resources.insert(resources.end(), r.begin(), r.end());
    };

    add("EM_B", components("EM_B"));
    add("EM_E", components("EM_E"));
    add("EMPred_B", components("EMPred_B"));
    add("EMAvg_E", components("EMAvg_E"));

    // the totals a synchronization coarsens, their ghosts refilled after it
    add("IonMoments", components("ions_charge_flux"));
    add("IonMoments", damn::amr::same_names({"ions_charge_density"}));

    // the electrons' own fields, each by its name (scalars), its components' (vectors, tensors)
    for (auto const& field : core::hybrid::electron_fields(*models_.hybrid.electron_closure))
        std::visit(damn::core::overloads{
                       [&](core::hybrid::ScalarFieldDescriptor const& f) {
                           add(f.name, damn::amr::same_names({f.name}));
                       },
                       [&](core::hybrid::VectorFieldDescriptor const& f) {
                           add(f.name, components(f.name));
                       },
                       [&](core::hybrid::TensorFieldDescriptor const& f) {
                           auto const names = damn::core::detail::tensor_field_names<2>(f.name);
                           add(f.name, damn::amr::same_names({names.begin(), names.end()}));
                       }},
                   field);

    for (auto const& pop : input_.ions)
    {
        auto const& name = pop.name;
        models_.hybrid.population_names.push_back(name);

        // every population's moments in one exchange
        add("IonPopBorderSum", components(name + "_flux"));
        add("IonPopBorderSum",
            damn::amr::same_names({name + "_density", name + "_charge_density"}));
        // the same, as ghost fills (after a synchronization)
        add("IonPopMoments", components(name + "_flux"));
        add("IonPopMoments", damn::amr::same_names({name + "_density", name + "_charge_density"}));
    }
    models_.hybrid.particle_routes.emplace(models_.hybrid.population_names);
}



} // namespace plamn


namespace plamn::detail
{
inline auto& fan_out_routes()
{
    struct Routes
    {
        std::mutex mutex;
        std::vector<std::pair<void const*, damn::core::FanOutTo>> live;
    };
    static Routes routes;
    return routes;
}

inline void install_fan_out(void const* const owner, damn::core::FanOutTo const& route)
{
    auto& routes = fan_out_routes();
    std::lock_guard const lock{routes.mutex};
    std::erase_if(routes.live, [&](auto const& r) { return r.first == owner; });
    routes.live.emplace_back(owner, route);
    damn::core::fan_out_to() = route;
}

inline void remove_fan_out(void const* const owner)
{
    auto& routes = fan_out_routes();
    std::lock_guard const lock{routes.mutex};
    if (!std::erase_if(routes.live, [&](auto const& r) { return r.first == owner; }))
        return; // none installed: the route in use is another's, or none
    damn::core::fan_out_to()
        = routes.live.empty() ? damn::core::FanOutTo{} : routes.live.back().second;
}

inline void fan_out_on_pools(std::size_t const n, damn::core::FanOutTask const task)
{
    if (damn::mpi::scope_timing_active())
        for (std::size_t t = 0; t < n; ++t)
            task(t);
    else
        damn::core::ThreadPool::fan_out_run(n, task);
}
} // namespace plamn::detail

#endif // PLAMN_SIMULATOR_SIMULATOR_SETUP_HPP
