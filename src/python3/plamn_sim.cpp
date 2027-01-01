// plamn_cpp_<id>: one simulator build permutation, as pyphare's cpp_<id> modules, from the
//  plamn_sim_opts.hpp ./mkn.py writes for it: doc/src/python3/plamn_sim.md

#include "plamn/initializer/data_provider.hpp"

#include "plamn_data_wrangler.hpp"
#include "plamn_dict.hpp"
#include "plamn_particles.hpp"
#include "plamn_sim_opts.hpp"
#include "plamn_step_hooks.hpp"

#include "plamn/input/from_dict.hpp"
#include "plamn/reset.hpp"

#include "plamn/simulator/diagnostics.hpp"
#include "plamn/simulator/simulator.hpp"

#include "damn/core/exec/thread_pool.hpp"
#include "damn/session.hpp"

#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <memory>


namespace
{
auto constexpr opts = plamn::python3::sim_opts;
static_assert(opts.mhd_axes_consistent(),
              "plamn: MHD reconstruction, limiter, riemann: all or none");
static_assert(opts.fk_consistent(), "plamn: the fully kinetic model alone, with an interp_order");
// pyphare's simulator: the diagnostics with it (pyphare dumps through it). A template on the
//  build's options: nanobind tells bound types apart by their C++ name across modules, a plain
//  struct here is named alike in every plamn_cpp_<id>, and a process loading two (1D, then 2D)
//  would wrap one's simulators with the other's class
template<auto o>
struct SimulatorOf : plamn::Simulator<o>
{
    // dict: pyphare's, read as this build reads it (its dimension; its models, a dict naming none)
    //  Its functions python callables, called one at a time, unless python is free threaded with
    //  its GIL off (python3::gil_on)
    explicit SimulatorOf(plamn::initializer::Dict const& dict)
        : SimulatorOf{dict, !plamn::python3::gil_on()}
    {
    }
    plamn::simulator::Diagnostics diagnostics;
    // its python functions called from the pools (the GIL off when it was made), for good: its
    //  initialization detached from the interpreter then only (detached)
    bool const concurrent_python;

private:
    SimulatorOf(plamn::initializer::Dict const& dict, bool const concurrent)
        : plamn::Simulator<o>{input_of(dict, concurrent)}
        , concurrent_python{concurrent}
    {
        plamn::simulator::attach_diagnostics(*this, diagnostics);
    }

    static plamn::input::Simulation input_of(plamn::initializer::Dict const& dict,
                                             bool const concurrent)
    {
        plamn::input::dict::Reader reader{dict, !concurrent};
        return plamn::input::from_dict(reader, o.dimension,
                                       !plamn::Simulator<o>::Models_t::hybrid_on);
    }
};
using Simulator = SimulatorOf<opts>;

// fn() detached from the interpreter when sim calls its python functions from the pools (each
//  attaching): a thread waiting on them attached would hold up a stop-the-world (a collection)
//  one of them starts, for ever. Else as called, the GIL held: as on a python with a GIL, no
//  other python thread runs meanwhile
decltype(auto) detached([[maybe_unused]] auto const& sim, auto&& fn)
{
    if constexpr (plamn::python3::free_threaded)
        if (sim.concurrent_python)
        {
            nb::gil_scoped_release released;
            return fn();
        }
    return fn();
}

// particles, the hybrid levels' data: a template, so a build without hybrid never instantiates
//  them
template<typename Sim>
void bind_hybrid(nb::class_<Sim>& simulator, nb::module_& m)
{
    if constexpr (plamn::solver::has_hybrid_v<Sim::options>)
    {
        simulator.def("particle_count", &Sim::particle_count, nb::arg("level") = 0)
            .def("total_particle_count", &Sim::total_particle_count, nb::arg("level") = 0)
            .def("particle_counts_per_rank", &Sim::particle_counts_per_rank, nb::arg("level") = 0)
            .def("summary", &Sim::summary)
            .def(
                "patch_count",
                [](Sim& self, std::size_t const level) {
                    return damn::amr::size(self.level(level));
                },
                nb::arg("level") = 0);

        // the initialization in phases (doc/simulator/initialization.md): setup() without
        //  initialize(), then per level make_level, init_fields, init_particles, init_moments,
        //  then finish_init
        using InitFrom = Sim::InitFrom;
        using Ints     = std::array<int, Sim::dimension>;
        nb::enum_<InitFrom>(m, "InitFrom")
            .value("functions", InitFrom::functions)
            .value("coarser", InitFrom::coarser);
        simulator
            .def(
                "make_level",
                [](Sim& self, std::size_t const level,
                   std::vector<std::pair<Ints, Ints>> const& in) {
                    std::vector<typename Sim::Box_t> boxes;
                    for (auto const& [lower, upper] : in)
                        boxes.emplace_back(lower, upper);
                    self.make_level(level, boxes);
                },
                nb::arg("level"), nb::arg("boxes"))
            .def(
                "init_fields",
                [](Sim& sim, std::size_t const ln, typename Sim::InitFrom const from) {
                    detached(sim, [&] { sim.init_fields(ln, from); });
                },
                nb::arg("level"), nb::arg("source"))
            .def(
                "init_particles",
                [](Sim& sim, std::size_t const ln, typename Sim::InitFrom const from) {
                    detached(sim, [&] { sim.init_particles(ln, from); });
                },
                nb::arg("level"), nb::arg("source"))
            .def("init_moments", &Sim::init_moments, nb::arg("level"))
            .def("finish_init", &Sim::finish_init)
            .def("reset_init", &Sim::reset_init)
            .def("init_phase", &Sim::init_phase, nb::arg("level"));
        plamn::python3::declare_data_wrangler<Sim>(m);
        plamn::python3::declare_particles<
            typename plamn::solver::HybridModel<Sim::options>::Patch_t>(m);
    }
}

// this module's damn (RTLD_LOCAL: its own threads): joined before the statics they use go
auto const session = damn::make_session();
} // namespace


NB_MODULE(PLAMN_SIM_MODULE, m)
{
    // this module's damn is its own (python loads modules apart): plamn_etc's life cycle resets it
    nb::module_::import_("plamn.plamn_etc")
        .attr("add_module_reset")(reinterpret_cast<std::uintptr_t>(&plamn::reset));

    auto simulator = nb::class_<Simulator>(m, "Simulator");
    simulator.def("initialize", [](Simulator& self) { detached(self, [&] { self.initialize(); }); })
        .def("advance", [](Simulator& self) { return self.advance(); })
        // the step's ops through python's hooks: doc/simulator/step_hooks.md
        .def(
            "advance_with",
            [](Simulator& self, nb::object const& hooks) {
                return plamn::python3::advance_with(self, hooks);
            },
            nb::arg("hooks"))
        .def("clusters", &Simulator::clusters, nb::arg("level"))
        .def("coupled", &Simulator::coupled, nb::arg("level"))
        .def("startTime", &Simulator::startTime)
        .def("currentTime", &Simulator::currentTime)
        .def("time_ratio", &Simulator::time_ratio,
             nb::arg("level") = 1) // level's steps a coarser one's
        .def("endTime", &Simulator::endTime)
        .def("finished", &Simulator::finished)
        .def("timeStep", &Simulator::timeStep)
        .def("to_str", &Simulator::to_str)
        .def("domain_box", &Simulator::domainBox)
        .def("cell_width", &Simulator::cellWidth)
        .def("flush_diagnostics",
             [](Simulator& self) { plamn::simulator::flush_diagnostics(self.diagnostics); })
        .def(
            "dump_diagnostics",
            [](Simulator& self, double const timestamp, double const timestep) {
                return plamn::simulator::dump_diagnostics(self, self.diagnostics, timestamp,
                                                          timestep);
            },
            nb::arg("timestamp"), nb::arg("timestep"))
        .def("dump_restarts", &Simulator::dump_restarts, nb::arg("timestamp"), nb::arg("timestep"))
        // read back, for tests
        .def("domain_values", &Simulator::domain_values, nb::arg("name"), nb::arg("level") = 0)
        .def("n_levels", &Simulator::n_levels)
        .def("memory", &Simulator::memory)
        .def("substep_dts", &Simulator::substep_dts, nb::arg("level"))
        // over ranks (collective)
        .def("all_domain_values", &Simulator::all_domain_values, nb::arg("name"),
             nb::arg("level") = 0)
        .def("level_values", &Simulator::level_values, nb::arg("name"), nb::arg("level") = 0)
        .def("composite_totals", &Simulator::composite_totals)
        .def(
            "level_field", // (boxes: (lower, upper) per box, their values in C order, dual per
                           //  direction): plamn.amr.level_points derives the points
            [](Simulator& self, std::string const& name, std::size_t const level) {
                auto f = self.level_field(name, level);
                std::vector<std::pair<std::vector<int>, std::vector<int>>> boxes;
                for (auto const& box : f.boxes)
                    boxes.emplace_back(std::vector<int>(box.lower.begin(), box.lower.end()),
                                       std::vector<int>(box.upper.begin(), box.upper.end()));
                return std::make_tuple(std::move(boxes), std::move(f.values),
                                       std::vector<bool>(f.dual.begin(), f.dual.end()));
            },
            nb::arg("name"), nb::arg("level") = 0)
        .def("rank", &Simulator::rank)
        .def(
            "all_patch_count",
            [](Simulator& self, std::size_t const level) {
                return self.hierarchy().levels.at(level).patches.size();
            },
            nb::arg("level") = 0)
        .def(
            "all_patch_boxes", // every patch of the level, (lower, upper) in its cells
            [](Simulator& self, std::size_t const level) {
                std::vector<std::pair<std::vector<int>, std::vector<int>>> boxes;
                for (auto const& p : self.hierarchy().levels.at(level).patches)
                    boxes.emplace_back(std::vector<int>(p.box.lower.begin(), p.box.lower.end()),
                                       std::vector<int>(p.box.upper.begin(), p.box.upper.end()));
                return boxes;
            },
            nb::arg("level") = 0)
        .def("ranks", &Simulator::ranks)
        .def("thread_pools", // damn's pools as the setup configured them: (pools, threads each)
             [](Simulator&) {
                 using Pool = damn::core::ThreadPool;
                 return std::pair{Pool::n_pools, Pool::threads_per_pool};
             })
        .def_prop_ro_static("dims", [](nb::handle) { return Simulator::dimension; })
        .def_prop_ro_static("interp_order", [](nb::handle) { return Simulator::interp_order; })
        .def_prop_ro_static("refined_particle_nbr",
                            [](nb::handle) { return Simulator::nbRefinedPart; });

    bind_hybrid(simulator, m);

    m.def("make_simulator",
          [](plamn::python3::Dict const& dict) { return std::make_unique<Simulator>(dict.dict); });
}
