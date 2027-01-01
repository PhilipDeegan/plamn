// the simulation input read from the dict a Python input fills (input/from_dict.hpp, a reader per
//  DAO: input/dict/*.hpp), against the same simulation written as C++ DAOs:
//  tst/plamn/input/<case>.dict.yaml, every key two Python inputs add (tst/plamn/python/
//  test_input_dict.py checks they still do), filled into a dict here as the Python module does,
//  with a function per path that names it; the readers alone on dicts of their own keys

#include "plamn/initializer/data_provider.hpp"

#include "plamn/core/boundary/boundary_defs.hpp"
#include "plamn/core/models/options/mhd_options_def.hpp"

#include "plamn/solver/work_mode.hpp"

#include "plamn/input/boundaries.hpp"
#include "plamn/input/coupling.hpp"
#include "plamn/input/decoupling.hpp"
#include "plamn/input/diagnostics.hpp"
#include "plamn/input/dict/boundaries.hpp"
#include "plamn/input/dict/coupling.hpp"
#include "plamn/input/dict/execution.hpp"
#include "plamn/input/dict/fully_kinetic.hpp"
#include "plamn/input/dict/mhd.hpp"
#include "plamn/input/dict/models.hpp"
#include "plamn/input/dict/output.hpp"
#include "plamn/input/execution.hpp"
#include "plamn/input/from_dict.hpp"
#include "plamn/input/mhd.hpp"
#include "plamn/input/models.hpp"
#include "plamn/input/ohm.hpp"
#include "plamn/input/restarts.hpp"
#include "plamn/input/simulation.hpp"

#include "damn/core/data/clusters.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/input/amr.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace
{
using namespace plamn::input;
using plamn::initializer::Dict;
using Mode  = TimeStepper::Mode;
using Steps = TimeStepper::Steps;

// what a finite setting refuses
static constexpr std::array invalid_floats{std::numeric_limits<double>::quiet_NaN(),
                                           std::numeric_limits<double>::infinity(),
                                           -std::numeric_limits<double>::infinity()};

// a function in the dict: its path
struct Named
{
    std::string path;
    plamn::initializer::FunctionResult operator()(plamn::initializer::Coordinates) const
    {
        return {};
    }
};

std::vector<std::string> sorted(std::vector<std::string> v)
{
    std::ranges::sort(v);
    return v;
}

std::string named(Profile const& profile)
{
    auto const* f = profile.function.target<Named>();
    return f ? f->path : "";
}

// a value as written: strings quoted, lists [a, b] (no commas or quotes inside the values)
std::string unquoted(std::string text)
{
    std::erase_if(text, [](char const c) { return c == '"' or c == '[' or c == ']'; });
    std::ranges::replace(text, ',', ' ');
    return text;
}

template<typename T>
std::vector<T> list(std::string const& text)
{
    std::vector<T> out;
    std::istringstream in{unquoted(text)};
    for (T v; in >> v;)
        out.push_back(v);
    return out;
}

// the dict's tree in YAML (tst/plamn/python/test_input_dict.py): two spaces per level, a node
//  "name:", a leaf "name: !type[ value]", type the Python module's add_<type>; without a leaf
//  left out
Dict dict_of(std::string const& kase, std::string const& without = "")
{
    auto const file = std::filesystem::path{__FILE__}.parent_path() / (kase + ".dict.yaml");
    std::ifstream in{file};
    if (!in)
        throw std::runtime_error("no " + file.string());
    Dict dict;
    std::vector<std::string> nodes; // the path to the line's parent: a name per level
    for (std::string line; std::getline(in, line);)
    {
        auto const indent = line.find_first_not_of(' ');
        auto const colon  = line.find(':', indent);
        auto const name   = line.substr(indent, colon - indent);
        nodes.resize(indent / 2);
        if (colon + 1 == line.size()) // a node: its leaves on the lines after it, a level deeper
        {
            nodes.push_back(name);
            continue;
        }
        std::string path;
        for (auto const& node : nodes)
            path += node + "/";
        path += name;
        if (path == without)
            continue;
        auto const tag   = colon + 3; // after ": !"
        auto const space = line.find(' ', tag);
        auto const type  = line.substr(tag, space - tag);
        auto const value = space == std::string::npos ? "" : unquoted(line.substr(space + 1));
        if (type == "string")
            cppdict::add(path, value, dict);
        else if (type == "int")
            cppdict::add(path, std::stoi(value), dict);
        else if (type == "double")
            cppdict::add(path, std::stod(value), dict);
        else if (type == "bool")
            cppdict::add(path, value == "true", dict);
        else if (type == "size_t")
            cppdict::add(path, std::size_t{std::stoul(value)}, dict);
        else if (type == "optional_size_t")
            cppdict::add(path,
                         value.empty() ? std::optional<std::size_t>{}
                                       : std::optional<std::size_t>{std::stoul(value)},
                         dict);
        else if (type == "vector_int")
            cppdict::add(path, list<int>(value), dict);
        else if (type == "vector_string")
            cppdict::add(path, list<std::string>(value), dict);
        else if (type == "function")
            cppdict::add(path, plamn::initializer::InitFunction{Named{path}}, dict);
        else if (type == "space_time_function")
            cppdict::add(
                path,
                plamn::initializer::SpaceTimeFunction{[](plamn::initializer::Coordinates, double) {
                    return plamn::initializer::FunctionResult{};
                }},
                dict);
        else
            throw std::runtime_error(path + ": no type " + type);
    }
    return dict;
}

// the functions the dict holds, as C++ ones
Simulation with_functions(Simulation sim)
{
    std::string const pi = "simulation/ions/pop0/particle_initializer/";
    auto const at        = [](std::string const& path) { return Profile{Named{path}}; };
    auto& pop            = sim.ions.at(0);
    pop.density          = at(pi + "density");
    for (std::size_t c = 0; c < 3; ++c)
    {
        std::string const xyz(1, "xyz"[c]);
        pop.bulk_velocity[c]    = at(pi + "bulk_velocity_" + xyz);
        pop.thermal_velocity[c] = at(pi + "thermal_velocity_" + xyz);
        sim.electromag.magnetic[c]
            = at("simulation/electromag/magnetic/initializer/" + xyz + "_component");
    }
    return sim;
}

// the same simulation as C++ DAOs
Simulation uniform()
{
    Simulation sim{.grid          = {.cells = {100, 100}, .dl = {.3, .3}},
                   .time_stepper  = constant_steps({.time_step = .005, .time_step_nbr = 10}),
                   .models        = {Model::hybrid},
                   .max_mhd_level = 0,
                   // no LoadBalancer, no tagging: not registered (pyphare: active false)
                   .ohm = {.hyper_resistivity = .001}};
    sim.boundaries.x = sim.boundaries.y // pyphare declares none on a periodic grid's faces
        = {.lower = Boundary{}, .upper = Boundary{}};
    sim.ions.push_back({.name = "protons", .seed = 1});
    sim.electrons.set<Closure::isothermal>({.Te = .1});
    return sim;
}

Simulation harris()
{
    Simulation sim{.grid           = {.cells = {200, 100}, .dl = {.4, .4}},
                   .amr            = {.max_nbr_levels = 2},
                   .time_stepper   = constant_steps({.final_time = .05, .time_step = .005}),
                   .models         = {Model::hybrid},
                   .max_mhd_level  = 0,
                   .load_balancing = LoadBalancing{}, // tagging: pyphare's defaults, active
                   .ohm            = {.resistivity = .001, .hyper_resistivity = .002}};
    sim.amr.refinement.set<damn::input::Refinement::tagging>(
        {.threshold = .5, .quantities = {{.name = "B", .threshold = .5}}});
    sim.boundaries.x = sim.boundaries.y // pyphare declares none on a periodic grid's faces
        = {.lower = Boundary{}, .upper = Boundary{}};
    sim.ions.push_back({.name = "protons", .seed = 2});
    sim.electrons.set<Closure::isothermal>({.Te = 0});
    return sim;
}

// what the schema does not cover yet: read by the simulator from the dict
std::vector<std::string> const not_in_schema{};
void expect_same(Simulation const& read, Simulation const& cpp)
{
    EXPECT_EQ(read.name, cpp.name);
    EXPECT_EQ(read.log, cpp.log);
    EXPECT_EQ(read.time_ratio, cpp.time_ratio);
    EXPECT_EQ(read.init_sync, cpp.init_sync);
    EXPECT_EQ(read.interp_order, cpp.interp_order);
    EXPECT_EQ(read.refined_particle_nbr, cpp.refined_particle_nbr);
    EXPECT_EQ(read.grid.cells, cpp.grid.cells);
    EXPECT_EQ(read.grid.dl, cpp.grid.dl);
    EXPECT_EQ(read.grid.origin, cpp.grid.origin);
    EXPECT_EQ(read.grid.periodic, cpp.grid.periodic);
    for (std::size_t f = 0; f < 6; ++f)
    {
        auto const location = static_cast<plamn::core::BoundaryLocation>(f);
        auto const &rb = read.boundaries[location], &cb = cpp.boundaries[location];
        ASSERT_EQ(rb.has_value(), cb.has_value()) << f;
        if (rb)
        {
            EXPECT_EQ(rb->type, cb->type) << f;
        }
    }

    auto const &ra = read.amr, &ca = cpp.amr;
    EXPECT_EQ(ra.max_nbr_levels, ca.max_nbr_levels);
    EXPECT_EQ(ra.smallest_patch_size, ca.smallest_patch_size);
    EXPECT_EQ(ra.largest_patch_size, ca.largest_patch_size);
    EXPECT_EQ(ra.nesting_buffer, ca.nesting_buffer);
    EXPECT_EQ(ra.tag_buffer, ca.tag_buffer);
    EXPECT_EQ(ra.clustering, ca.clustering);
    EXPECT_EQ(ra.refinement_order, ca.refinement_order);
    ASSERT_EQ(ra.refinement.mode, ca.refinement.mode);
    using damn::input::Refinement;
    if (ra.refinement.mode == Refinement::tagging)
    {
        EXPECT_EQ(ra.refinement.get<Refinement::tagging>().method,
                  ca.refinement.get<Refinement::tagging>().method);
        auto const &rt = ra.refinement.get<Refinement::tagging>(),
                   &ct = ca.refinement.get<Refinement::tagging>();
        EXPECT_EQ(rt.threshold, ct.threshold);
        ASSERT_EQ(rt.quantities.size(), ct.quantities.size());
        for (std::size_t i = 0; i < rt.quantities.size(); ++i)
        {
            EXPECT_EQ(rt.quantities[i].name, ct.quantities[i].name);
            EXPECT_EQ(rt.quantities[i].threshold, ct.quantities[i].threshold);
            EXPECT_EQ(rt.quantities[i].parameters.size(), ct.quantities[i].parameters.size());
        }
        EXPECT_EQ(rt.tag_boxes.size(), ct.tag_boxes.size());
    }
    else
        EXPECT_EQ(ra.refinement.get<Refinement::boxes>().levels.size(),
                  ca.refinement.get<Refinement::boxes>().levels.size());

    ASSERT_EQ(read.time_stepper.steps.mode, cpp.time_stepper.steps.mode);
    auto const &rc = read.time_stepper.steps.get<Mode::constant>(),
               &cc = cpp.time_stepper.steps.get<Mode::constant>();
    EXPECT_EQ(rc.time_step, cc.time_step);
    EXPECT_EQ(rc.time_step_nbr, cc.time_step_nbr);
    EXPECT_DOUBLE_EQ(read.time_stepper.final_time, cpp.time_stepper.final_time);
    EXPECT_EQ(read.time_stepper.start_time, cpp.time_stepper.start_time);
    EXPECT_EQ(read.models, cpp.models);
    EXPECT_EQ(read.max_mhd_level, cpp.max_mhd_level);
    EXPECT_EQ(read.mhd.has_value(), cpp.mhd.has_value());

    ASSERT_EQ(read.load_balancing.has_value(), cpp.load_balancing.has_value());
    if (cpp.load_balancing)
    {
        auto const &rl = *read.load_balancing, &cl = *cpp.load_balancing;
        EXPECT_EQ(rl.mode, cl.mode);
        EXPECT_EQ(rl.tolerance, cl.tolerance);
        EXPECT_EQ(rl.automatic, cl.automatic);
        EXPECT_EQ(rl.next_rebalance, cl.next_rebalance);
        EXPECT_EQ(rl.max_next_rebalance, cl.max_next_rebalance);
        EXPECT_EQ(rl.next_rebalance_backoff, cl.next_rebalance_backoff);
        EXPECT_EQ(rl.every, cl.every);
        EXPECT_EQ(rl.on_init, cl.on_init);
    }
    EXPECT_EQ(read.regrid.mode, cpp.regrid.mode);
    EXPECT_EQ(read.regrid.pretag, cpp.regrid.pretag);
    EXPECT_EQ(read.regrid.hybrid_denoise, cpp.regrid.hybrid_denoise);
    EXPECT_EQ(read.regrid.mhd_denoise, cpp.regrid.mhd_denoise);
    EXPECT_EQ(read.decomposition.partition, cpp.decomposition.partition);
    EXPECT_EQ(read.decomposition.spill, cpp.decomposition.spill);
    EXPECT_EQ(read.decomposition.near_band, cpp.decomposition.near_band);
    EXPECT_EQ(read.decomposition.log, cpp.decomposition.log);
    EXPECT_EQ(read.decomposition.every, cpp.decomposition.every);

    EXPECT_EQ(read.ohm.resistivity, cpp.ohm.resistivity);
    EXPECT_EQ(read.ohm.hyper_resistivity, cpp.ohm.hyper_resistivity);
    EXPECT_EQ(read.ohm.hyper_mode, cpp.ohm.hyper_mode);

    ASSERT_EQ(read.ions.size(), cpp.ions.size());
    for (std::size_t i = 0; i < read.ions.size(); ++i)
    {
        auto const &r = read.ions[i], &c = cpp.ions[i];
        EXPECT_EQ(r.name, c.name);
        EXPECT_EQ(r.mass, c.mass);
        EXPECT_EQ(r.charge, c.charge);
        EXPECT_EQ(r.nbr_part_per_cell, c.nbr_part_per_cell);
        EXPECT_EQ(r.seed, c.seed);
        EXPECT_EQ(r.density_cut_off, c.density_cut_off);
        EXPECT_EQ(r.density_background, c.density_background);
        EXPECT_EQ(r.draws, c.draws);
        EXPECT_EQ(r.basis, c.basis);
    }
    EXPECT_EQ(read.electrons.mode, cpp.electrons.mode);
    EXPECT_EQ(read.electrons.get<Closure::isothermal>().Te,
              cpp.electrons.get<Closure::isothermal>().Te);
}

// each function from its path
void expect_functions(Simulation const& sim)
{
    std::string const pi = "simulation/ions/pop0/particle_initializer/";
    auto const& pop      = sim.ions.at(0);
    EXPECT_EQ(named(pop.density), pi + "density");
    for (std::size_t c = 0; c < 3; ++c)
    {
        std::string const xyz(1, "xyz"[c]);
        EXPECT_EQ(named(pop.bulk_velocity[c]), pi + "bulk_velocity_" + xyz);
        EXPECT_EQ(named(pop.thermal_velocity[c]), pi + "thermal_velocity_" + xyz);
        EXPECT_EQ(named(sim.electromag.magnetic[c]),
                  "simulation/electromag/magnetic/initializer/" + xyz + "_component");
        EXPECT_TRUE(sim.electromag.magnetic[c].python);
    }
}

} // namespace

TEST(InputFromDict, uniform)
{
    auto const dict = dict_of("uniform");
    plamn::input::dict::Reader from{dict};
    auto const sim = resolved(from_dict(from));
    expect_same(sim, resolved(with_functions(uniform())));
    expect_functions(sim);
    EXPECT_EQ(sorted(from.unread()), sorted(not_in_schema));
}

TEST(InputFromDict, harris)
{
    auto const dict = dict_of("harris");
    plamn::input::dict::Reader from{dict};
    auto const sim = resolved(from_dict(from));
    expect_same(sim, resolved(with_functions(harris())));
    expect_functions(sim);
    EXPECT_EQ(sorted(from.unread()), sorted(not_in_schema));
}

// MHD options with no MHD level: not read (a hybrid build runs a dict that has some), not checked
//  by resolved; read and refused once a level may be MHD
TEST(InputFromDict, unusedMhd)
{
    std::string const scheme = "simulation/algo/time_integrator_type";
    auto dict                = dict_of("uniform"); // HybridModel, max_mhd_level 0
    cppdict::add(scheme, 257, dict);
    plamn::input::dict::Reader from{dict};
    auto const sim = resolved(from_dict(from));
    EXPECT_FALSE(sim.mhd.has_value());
    EXPECT_EQ(from.unread(), std::vector<std::string>{scheme});

    cppdict::add("simulation/AMR/max_mhd_level", 1, dict);
    plamn::input::dict::Reader mhd{dict};
    EXPECT_THROW((void)from_dict(mhd), std::runtime_error);

    auto hybrid = with_functions(uniform());
    hybrid.mhd  = Mhd{}; // MHDOff: refused by check, a hybrid run's to ignore
    EXPECT_NO_THROW((void)resolved(hybrid));

    auto stateless          = with_functions(uniform()); // MHD alone, no initial state
    stateless.models        = {Model::mhd};
    stateless.max_mhd_level = std::nullopt; // every level
    stateless.mhd           = Mhd{.time_integrator = plamn::MHDOpts::TimeIntegratorType::TVDRK2};
    try
    {
        (void)resolved(stateless);
        ADD_FAILURE() << "no initial state, no restart: not refused";
    }
    catch (std::runtime_error const& e)
    {
        EXPECT_NE(std::string{e.what()}.find("mhd_state"), std::string::npos) << e.what();
    }
    stateless.restarts.load_path = "checkpoints/0.5"; // a restart's state from its file
    EXPECT_NO_THROW((void)resolved(stateless));

    auto modelless          = with_functions(uniform()); // no models: the build's
    modelless.models        = {};
    modelless.max_mhd_level = std::nullopt;
    modelless.mhd           = Mhd{};            // MHDOff: refused once a level is MHD
    EXPECT_NO_THROW((void)resolved(modelless)); // a hybrid build's: unused
    EXPECT_THROW((void)resolved(modelless, true), std::runtime_error); // MHD alone: checked

    EXPECT_FALSE(mhd_possible({Model::hybrid}, std::nullopt, std::nullopt));
    EXPECT_TRUE(mhd_possible({Model::hybrid, Model::mhd}, 1, std::nullopt));
    EXPECT_FALSE(mhd_possible({}, 0, true));
    EXPECT_FALSE(mhd_possible({}, std::nullopt, false));       // the build's: hybrid
    EXPECT_TRUE(mhd_possible({}, std::nullopt, std::nullopt)); // unknown: maybe
}

// tagging's quantities with their criterion's parameters, tag boxes from level 1, the regrid
TEST(InputDict, taggingAndRegrid)
{
    std::string const t = "simulation/AMR/refinement/tagging/";
    Dict dict;
    cppdict::add("simulation/AMR/max_nbr_levels", 3, dict);
    cppdict::add(t + "threshold", .2, dict);
    cppdict::add(t + "hybrid_method", std::string{"lohner-per-direction"}, dict);
    cppdict::add(t + "mhd_method", std::string{"lohner-per-direction"}, dict);
    cppdict::add(t + "nbr_quantities", 1, dict);
    cppdict::add(t + "Q0/name", std::string{"Bx"}, dict);
    cppdict::add(t + "Q0/threshold", .3, dict);
    cppdict::add(t + "Q0/reltol", .02, dict);
    cppdict::add(t + "tag_boxes/L1/nbr_boxes", 1, dict);
    for (auto const* side : {"lower", "upper"})
        for (auto const* xy : {"x", "y"})
            cppdict::add(t + "tag_boxes/L1/B0/" + side + "/" + xy,
                         std::string_view{side} == "lower" ? 20 : 39, dict);
    cppdict::add("simulation/AMR/regrid", std::string{"always"}, dict);
    cppdict::add(t + "pretag", true, dict);
    cppdict::add(t + "hybrid_denoise", 3, dict);
    cppdict::add(t + "mhd_denoise", 0, dict);

    plamn::input::dict::Reader reader{dict};
    auto const amr    = plamn::input::dict::amr(reader, 2);
    auto const regrid = plamn::input::dict::regrid(reader);
    EXPECT_TRUE(reader.unread().empty());
    using damn::input::Refinement;
    ASSERT_EQ(amr.refinement.mode, Refinement::tagging);
    auto const& tagging = amr.refinement.get<Refinement::tagging>();
    EXPECT_EQ(tagging.method, "lohner-per-direction");
    ASSERT_EQ(tagging.quantities.size(), 1u);
    EXPECT_EQ(tagging.quantities[0].name, "Bx");
    ASSERT_EQ(tagging.quantities[0].parameters.size(), 1u);
    EXPECT_EQ(tagging.quantities[0].parameters[0].name, "reltol");
    EXPECT_EQ(tagging.quantities[0].parameters[0].value, .02);
    ASSERT_EQ(tagging.tag_boxes.size(), 1u);
    EXPECT_EQ(tagging.tag_boxes[0][0].upper, (std::vector<int>{39, 39}));
    EXPECT_EQ(regrid.mode, Regrid::Mode::high);
    EXPECT_TRUE(regrid.pretag);
    EXPECT_EQ(regrid.hybrid_denoise, 3);
    EXPECT_EQ(regrid.mhd_denoise, 0);
    EXPECT_THROW(check(Regrid{.hybrid_denoise = 10}, 2), std::runtime_error); // past 3^2

    Dict common; // denoise: both models' where a model's own is not given
    cppdict::add(t + "denoise", 1, common);
    cppdict::add(t + "mhd_denoise", 2, common);
    plamn::input::dict::Reader both{common};
    auto const fallback = plamn::input::dict::regrid(both);
    EXPECT_EQ(fallback.hybrid_denoise, 1);
    EXPECT_EQ(fallback.mhd_denoise, 2);
    EXPECT_TRUE(both.unread().empty());

    auto old = dict; // the old tolerances, refused as pyphare refuses them
    cppdict::add(t + "params/reltol", .1, old);
    plamn::input::dict::Reader tolerances{old};
    EXPECT_THROW((void)plamn::input::dict::amr(tolerances, 2), std::runtime_error);

    cppdict::add(t + "mhd_method", std::string{"default"}, dict);
    plamn::input::dict::Reader two{dict};
    EXPECT_THROW(plamn::input::dict::amr(two, 2), std::runtime_error); // one method
    cppdict::add("simulation/AMR/regrid", std::string{"auto"}, dict);  // pyphare's: plamn's
    plamn::input::dict::Reader automatic{dict};
    EXPECT_EQ(plamn::input::dict::regrid(automatic).mode, Regrid::Mode::normal);
    cppdict::add("simulation/AMR/regrid_mode", std::string{"high"}, dict); // plamn's own key
    plamn::input::dict::Reader own{dict};
    EXPECT_EQ(plamn::input::dict::regrid(own).mode, Regrid::Mode::high);
    cppdict::add("simulation/AMR/regrid_mode", std::string{"auto"}, dict);
    plamn::input::dict::Reader rules{dict};
    EXPECT_EQ(plamn::input::dict::regrid(rules).mode, Regrid::Mode::automatic);
    cppdict::add("simulation/AMR/regrid", std::string{"sometimes"}, dict);
    plamn::input::dict::Reader bad{dict};
    EXPECT_THROW(plamn::input::dict::regrid(bad), std::runtime_error);
    cppdict::add("simulation/AMR/regrid", std::string{"auto"}, dict); // valid: only "low" refused
    cppdict::add("simulation/AMR/regrid_mode", std::string{"low"}, dict);
    plamn::input::dict::Reader low{dict};
    EXPECT_THROW(plamn::input::dict::regrid(low), std::runtime_error);
}

// pyphare's model names, and its max_mhd_level's default: every level for MHD alone, else none
TEST(InputDict, models)
{
    auto const read = [](std::vector<std::string> const& names) {
        Dict dict;
        cppdict::add("simulation/models", names, dict);
        plamn::input::dict::Reader reader{dict};
        auto const models = plamn::input::dict::models(reader);
        EXPECT_TRUE(reader.unread().empty());
        return models;
    };
    EXPECT_EQ(read({"HybridModel"}), std::vector<Model>{Model::hybrid});
    EXPECT_EQ(read({"MHDModel", "HybridModel"}), (std::vector<Model>{Model::mhd, Model::hybrid}));
    EXPECT_EQ(read({"FullyKineticModel"}), std::vector<Model>{Model::fully_kinetic});
    EXPECT_THROW((void)read({"FluidModel"}), std::runtime_error);
    Dict none;
    plamn::input::dict::Reader nothing{none};
    EXPECT_TRUE(plamn::input::dict::models(nothing).empty());

    EXPECT_EQ(mhd_levels({Model::mhd}, {}, 3, false), 3);
    EXPECT_EQ(mhd_levels({Model::hybrid}, {}, 3, true), 0);
    EXPECT_EQ(mhd_levels({}, {}, 3, true), 3); // the build's: MHD alone
    EXPECT_EQ(mhd_levels({Model::mhd, Model::hybrid}, 1, 3, false), 1);
    EXPECT_THROW((void)mhd_levels({Model::hybrid}, 1, 3, false), std::runtime_error);
    EXPECT_THROW((void)mhd_levels({}, 4, 3, false), std::runtime_error);
    // the fully kinetic model: every level, alone
    EXPECT_EQ(mhd_levels({Model::fully_kinetic}, {}, 3, false), 0);
    EXPECT_THROW((void)mhd_levels({Model::fully_kinetic}, 1, 3, false), std::runtime_error);
    EXPECT_THROW((void)mhd_levels({Model::mhd, Model::fully_kinetic}, 1, 3, false),
                 std::runtime_error);
    EXPECT_THROW((void)mhd_levels({Model::hybrid, Model::fully_kinetic}, {}, 3, false),
                 std::runtime_error);
}

// pyphare's domain_boundaries: a type each face, an inflow's state beside it
TEST(InputDict, boundaries)
{
    std::string const b = "simulation/grid/domain_boundaries/";
    using Type          = plamn::core::BoundaryType;
    Dict dict;
    cppdict::add(b + "xlower/type", static_cast<int>(Type::SuperMagnetofastInflow), dict);
    cppdict::add(b + "xlower/density", 1.5, dict);
    cppdict::add(b + "xlower/pressure", .2, dict);
    for (auto const* xyz : {"x", "y", "z"})
    {
        cppdict::add(b + "xlower/velocity/" + xyz, 2., dict);
        cppdict::add(b + "xlower/B/" + xyz, .5, dict);
    }
    cppdict::add(b + "xupper/type", static_cast<int>(Type::Open), dict);
    plamn::input::dict::Reader reader{dict};
    auto const boundaries = plamn::input::dict::boundaries(reader);
    EXPECT_TRUE(reader.unread().empty());
    auto const& inflow = boundaries[plamn::core::BoundaryLocation::XLower];
    ASSERT_TRUE(inflow and inflow->inflow);
    EXPECT_EQ(inflow->type, Type::SuperMagnetofastInflow);
    EXPECT_DOUBLE_EQ(inflow->inflow->density, 1.5);
    EXPECT_DOUBLE_EQ(inflow->inflow->B[2], .5);
    EXPECT_EQ(boundaries[plamn::core::BoundaryLocation::XUpper]->type, Type::Open);
    EXPECT_FALSE(boundaries[plamn::core::BoundaryLocation::YLower].has_value());
    EXPECT_NO_THROW(
        check(boundaries, damn::input::Grid{.cells = {10}, .dl = {1.}, .periodic = {false}}));

    Dict wide;
    cppdict::add(b + "xlower/type", 9, wide);
    plamn::input::dict::Reader refused{wide};
    EXPECT_THROW((void)plamn::input::dict::boundaries(refused), std::runtime_error);
}

// plamn's Python execution trees: threading, tiling, clusters, work_mode
TEST(InputDict, execution)
{
    std::string const s = "simulation/";
    Dict dict;
    cppdict::add(s + "threading/pools", 2, dict);
    cppdict::add(s + "tiling/mode", std::string{"count"}, dict);
    cppdict::add(s + "tiling/count/counts", std::vector<int>{2, 3}, dict);
    cppdict::add(s + "clusters/mode", std::string{"coupling"}, dict);
    cppdict::add(s + "clusters/coupling/lag", 2, dict);
    cppdict::add(s + "work_mode/mode", std::string{"distance_first_overlaps"}, dict);
    cppdict::add(s + "work_mode/clusters", 1, dict);
    cppdict::add(s + "work_mode/timeline", std::string{"tl"}, dict);
    cppdict::add(s + "work_mode/groups/finer", 3, dict);
    cppdict::add(s + "work_mode/groups/steal", 0, dict);
    plamn::input::dict::Reader reader{dict};
    auto const e = plamn::input::dict::execution(reader);
    EXPECT_TRUE(reader.unread().empty());
    EXPECT_EQ(e.threading.pools, 2u);
    EXPECT_EQ(e.threading.threads_per_pool, 1u);
    EXPECT_EQ(e.tiling.mode, damn::core::TilingMode::count);
    EXPECT_EQ(e.clusters.mode, damn::core::ClustersMode::coupling);
    EXPECT_EQ(e.clusters.get<damn::core::ClustersMode::coupling>().lag, 2u);
    EXPECT_EQ(e.work_mode.mode, plamn::solver::WorkMode::distance_first_overlaps);
    EXPECT_TRUE(e.cluster_steps);
    EXPECT_EQ(e.timeline, "tl");
    EXPECT_EQ(e.groups.finer, 3u);
    EXPECT_FALSE(e.groups.steal);
    EXPECT_NO_THROW(check(e));

    auto unheld = e; // blocks without its tree
    unheld.clusters.select("blocks");
    EXPECT_THROW(check(unheld), std::exception);
    auto threadless            = e;
    threadless.threading.pools = 0;
    EXPECT_THROW(check(threadless), std::runtime_error);
    for (double const v : invalid_floats)
    {
        auto bordered                = e;
        bordered.tuning.chunk_border = v;
        EXPECT_THROW(check(bordered), std::runtime_error) << v;
        auto slack              = e;
        slack.tuning.over_alloc = v;
        EXPECT_THROW(check(slack), std::runtime_error) << v;
    }

    Dict negative;
    cppdict::add(s + "work_mode/groups/finer", -1, negative);
    plamn::input::dict::Reader refused{negative};
    EXPECT_THROW((void)plamn::input::dict::execution(refused), std::runtime_error);

    for (auto const* tree : {"tiling/fit/max_tile_size", "clusters/blocks/cells"})
    { // a tree without its mode: refused, not the default
        Dict modeless;
        cppdict::add(std::string{"simulation/"} + tree, std::vector<int>{4}, modeless);
        plamn::input::dict::Reader unmoded{modeless};
        EXPECT_THROW((void)plamn::input::dict::execution(unmoded), std::runtime_error) << tree;
    }
}

// pyphare's diagnostics and restarts: what is written, when, where
TEST(InputDict, output)
{
    std::string const d = "simulation/diagnostics/", rs = "simulation/restarts/";
    Dict dict;
    for (auto const* q : {"/EM_B", "/EM_E"})
    {
        auto const at = d + "electromag/electromag" + (q[4] == 'B' ? "0/" : "1/");
        cppdict::add(at + "type", std::string{"electromag"}, dict);
        cppdict::add(at + "quantity", std::string{q}, dict);
        cppdict::add(at + "write_timestamps", std::vector<double>{0., .5}, dict);
        cppdict::add(at + "flush_every", std::size_t{0}, dict);
        cppdict::add(at + "n_attributes", std::size_t{2}, dict);
        cppdict::add(at + "attribute_0_key", std::string{"heat_capacity_ratio"}, dict);
        cppdict::add(at + "attribute_0_value", 1.4, dict);
        cppdict::add(at + "attribute_1_key", std::string{"serialized_simulation"}, dict);
        cppdict::add(at + "attribute_1_value", std::string{"sim"}, dict);
    }
    cppdict::add(d + "fluid/fluid0/quantity", std::string{"/ions/density"}, dict);
    cppdict::add(d + "format", std::string{"pharevtkhdf"}, dict);
    cppdict::add(d + "filePath", std::string{"out"}, dict);
    cppdict::add(d + "mode", std::string{"overwrite"}, dict);
    cppdict::add(d + "fine_dump_lvl_max", 2, dict);
    cppdict::add(rs + "filePath", std::string{"checkpoints"}, dict);
    cppdict::add(rs + "write_timestamps", std::vector<double>{1.}, dict);
    cppdict::add(rs + "serialized_simulation", std::string{"sim"}, dict);
    plamn::input::dict::Reader reader{dict};
    auto const diags    = plamn::input::dict::diagnostics(reader);
    auto const restarts = plamn::input::dict::restarts(reader);
    EXPECT_TRUE(reader.unread().empty());

    using plamn::input::DiagnosticType;
    ASSERT_EQ(diags.list.size(), 3u);
    EXPECT_EQ(diags.list[1].quantity, "/EM_E");
    EXPECT_EQ(diags.list[2].type, DiagnosticType::fluid);
    EXPECT_EQ(diags.list[0].flush_every, 0u);
    ASSERT_EQ(diags.list[0].attributes.size(), 2u);
    EXPECT_EQ(std::get<double>(diags.list[0].attributes[0].value), 1.4);
    EXPECT_EQ(std::get<std::string>(diags.list[0].attributes[1].value), "sim");
    EXPECT_EQ(diags.format, plamn::input::DiagnosticFormat::pharevtkhdf);
    EXPECT_EQ(diags.dir, "out");
    EXPECT_TRUE(diags.overwrite);
    EXPECT_EQ(diags.fine_dump_lvl_max, 2);
    EXPECT_NO_THROW(check(diags));
    EXPECT_EQ(restarts.dir, "checkpoints");
    EXPECT_EQ(restarts.timestamps, std::vector<double>{1.});
    EXPECT_TRUE(restarts.load_path.empty());
    EXPECT_NO_THROW(check(restarts));

    auto dirless = restarts;
    dirless.dir.clear();
    EXPECT_THROW(check(dirless), std::runtime_error);
    auto backwards               = diags;
    backwards.list[0].timestamps = {-1.};
    EXPECT_THROW(check(backwards), std::runtime_error);

    Dict misfiled;
    cppdict::add(d + "fluid/fluid0/quantity", std::string{"/EM_B"}, misfiled);
    cppdict::add(d + "fluid/fluid0/type", std::string{"electromag"}, misfiled);
    plamn::input::dict::Reader refused{misfiled};
    EXPECT_THROW((void)plamn::input::dict::diagnostics(refused), std::runtime_error);

    Dict quantityless; // an entry without its quantity: refused, not the type's end
    cppdict::add(d + "electromag/electromag0/write_timestamps", std::vector<double>{0.},
                 quantityless);
    cppdict::add(d + "electromag/electromag1/quantity", std::string{"/EM_E"}, quantityless);
    plamn::input::dict::Reader unnamed{quantityless};
    EXPECT_THROW((void)plamn::input::dict::diagnostics(unnamed), std::runtime_error);
}

// the coupling's pieces by name (plamn/coupling.py), refused names and the pieces not yet
//  implemented; the decoupling's mode and its band
TEST(InputDict, couplingAndDecoupling)
{
    std::string const c = "simulation/AMR/coupling/";
    std::string const d = "simulation/AMR/decoupling/";
    auto const coupled  = [&](std::string const& key, auto const value) {
        Dict dict;
        cppdict::add(c + "feedback", std::string{"sync"}, dict);
        cppdict::add(c + key, value, dict);
        plamn::input::dict::Reader reader{dict};
        auto const coupling = plamn::input::dict::coupling(reader);
        EXPECT_TRUE(reader.unread().empty());
        return coupling;
    };
    auto const sync = coupled("pressure", std::string{"three_halves"});
    EXPECT_EQ(sync.feedback, Coupling::Feedback::sync);
    EXPECT_EQ(sync.pressure, Coupling::Pressure::three_halves);
    EXPECT_EQ(sync.momentum, Coupling::Momentum::with_pe); // the default
    EXPECT_NO_THROW(check(sync));
    EXPECT_EQ(coupled("band_cells", 3).band_cells, 3u);
    EXPECT_THROW((void)coupled("band_cells", 0), std::runtime_error);
    EXPECT_THROW((void)coupled("energy", std::string{"kinetic"}), std::runtime_error);
    EXPECT_THROW(check(coupled("area", std::string{"band"})), std::runtime_error); // #238

    auto reflux     = sync;
    reflux.feedback = Coupling::Feedback::reflux;
    reflux.timing   = Coupling::Timing::substep_average;
    EXPECT_THROW(check(reflux), std::runtime_error); // #238

    Dict none;
    plamn::input::dict::Reader nothing{none};
    EXPECT_EQ(plamn::input::dict::coupling(nothing).feedback, Coupling::Feedback::none);
    EXPECT_EQ(plamn::input::dict::decoupling(nothing).mode, DecouplingMode::none);

    Dict band;
    cppdict::add(d + "mode", std::string{"band"}, band);
    cppdict::add(d + "band/band", 3, band);
    cppdict::add(d + "band/edge", 4, band);
    plamn::input::dict::Reader banded{band};
    auto const decoupling = plamn::input::dict::decoupling(banded);
    EXPECT_TRUE(banded.unread().empty());
    ASSERT_EQ(decoupling.mode, DecouplingMode::band);
    EXPECT_EQ(decoupling.get<DecouplingMode::band>().band, 3);
    EXPECT_EQ(decoupling.get<DecouplingMode::band>().edge, 4);

    auto stale = decoupling;
    stale.set<DecouplingMode::band>({.band = 3, .edge = -1});
    EXPECT_THROW(check(stale), std::runtime_error);

    Dict treeless; // mode band, its band and edge not given
    cppdict::add(d + "mode", std::string{"band"}, treeless);
    plamn::input::dict::Reader bare{treeless};
    EXPECT_ANY_THROW(check(plamn::input::dict::decoupling(bare)));

    Dict halved; // a band tree half given: refused, not defaulted
    cppdict::add(d + "mode", std::string{"band"}, halved);
    cppdict::add(d + "band/band", 3, halved);
    plamn::input::dict::Reader half{halved};
    EXPECT_THROW((void)plamn::input::dict::decoupling(half), std::runtime_error);

    Dict modeless; // a band tree without its mode: refused, not none
    cppdict::add(d + "band/band", 3, modeless);
    cppdict::add(d + "band/edge", 4, modeless);
    plamn::input::dict::Reader unmoded{modeless};
    EXPECT_THROW((void)plamn::input::dict::decoupling(unmoded), std::runtime_error);

    Dict misnamed; // a band tree without its leaves, with or without the mode: refused
    cppdict::add(d + "band/width", 3, misnamed);
    plamn::input::dict::Reader widthless{misnamed};
    EXPECT_THROW((void)plamn::input::dict::decoupling(widthless), std::runtime_error);
    cppdict::add(d + "mode", std::string{"band"}, misnamed);
    plamn::input::dict::Reader widthed{misnamed};
    EXPECT_THROW((void)plamn::input::dict::decoupling(widthed), std::runtime_error);

    Dict unknown;
    cppdict::add(d + "mode", std::string{"stripes"}, unknown);
    plamn::input::dict::Reader refused{unknown};
    EXPECT_ANY_THROW((void)plamn::input::dict::decoupling(refused));
}

// the MHD model's keys as pyphare writes them, those it writes again the same; none: no MHD
// the fully kinetic model's keys, read only with simulation/fully_kinetic
TEST(InputDict, fullyKinetic)
{
    std::string const s = "simulation/";
    auto const of       = [&](double const cleaning, bool const mask = false) {
        Dict dict;
        cppdict::add(s + "fully_kinetic", true, dict);
        cppdict::add(s + "c_over_va", 10., dict);
        cppdict::add(s + "current_filter_passes", 2, dict);
        cppdict::add(s + "divergence_cleaning", cleaning, dict);
        cppdict::add(s + "boundary_cleaning_mask", mask, dict);
        return dict;
    };

    auto const dict = of(.5);
    plamn::input::dict::Reader reader{dict};
    auto const fk = plamn::input::dict::fully_kinetic(reader);
    EXPECT_TRUE(reader.unread().empty());
    ASSERT_TRUE(fk.has_value());
    EXPECT_DOUBLE_EQ(fk->c_over_va, 10.);
    EXPECT_EQ(fk->current_filter_passes, 2);
    EXPECT_DOUBLE_EQ(fk->divergence_cleaning, .5);
    EXPECT_FALSE(fk->boundary_cleaning_mask);

    static constexpr std::array outside_marder_limit{1., -.1};
    auto const refused = [&](double const cleaning) {
        auto const bad = of(cleaning);
        plamn::input::dict::Reader r{bad};
        EXPECT_THROW((void)plamn::input::dict::fully_kinetic(r), std::runtime_error) << cleaning;
    };
    for (double const cleaning : outside_marder_limit)
        refused(cleaning);
    for (double const cleaning : invalid_floats)
        refused(cleaning);
    { // refinement only
        auto const masked = of(.5, true);
        plamn::input::dict::Reader r{masked};
        EXPECT_THROW((void)plamn::input::dict::fully_kinetic(r), std::runtime_error);
    }

    // without simulation/fully_kinetic: none, its keys unread
    Dict hybrid;
    cppdict::add(s + "c_over_va", 10., hybrid);
    plamn::input::dict::Reader r{hybrid};
    EXPECT_FALSE(plamn::input::dict::fully_kinetic(r).has_value());
    EXPECT_FALSE(r.unread().empty());
}

TEST(InputDict, mhd)
{
    using Scheme         = plamn::MHDOpts::TimeIntegratorType;
    std::string const a  = "simulation/algo/";
    std::string const fv = a + "fv_method/";
    auto const of        = [&](double const ct_resistivity) {
        Dict dict;
        cppdict::add(a + "time_integrator_type", static_cast<int>(Scheme::TVDRK3), dict);
        cppdict::add(fv + "heat_capacity_ratio", 1.4, dict);
        cppdict::add(fv + "resistivity", .01, dict);
        cppdict::add(fv + "hyper_resistivity", .002, dict);
        cppdict::add(fv + "hyper_mode", 1, dict);
        cppdict::add(fv + "hall", true, dict);
        for (auto const* op : {"to_primitive", "to_conservative"})
            cppdict::add(a + op + "/heat_capacity_ratio", 1.4, dict);
        cppdict::add("simulation/mhd_state/to_conservative_init/heat_capacity_ratio", 1.4, dict);
        cppdict::add(a + "constrained_transport/resistivity", ct_resistivity, dict);
        cppdict::add(a + "constrained_transport/hyper_resistivity", .002, dict);
        cppdict::add(a + "constrained_transport/hyper_mode", 1, dict);
        return dict;
    };

    auto const dict = of(.01);
    plamn::input::dict::Reader reader{dict};
    auto const mhd = plamn::input::dict::mhd(reader);
    EXPECT_TRUE(reader.unread().empty());
    ASSERT_TRUE(mhd.has_value());
    EXPECT_EQ(mhd->time_integrator, Scheme::TVDRK3);
    EXPECT_DOUBLE_EQ(mhd->gamma, 1.4);
    EXPECT_DOUBLE_EQ(mhd->resistivity, .01);
    EXPECT_DOUBLE_EQ(mhd->hyper_resistivity, .002);
    EXPECT_EQ(mhd->hyper_mode, Ohm::HyperMode::spatial);
    EXPECT_TRUE(mhd->hall);
    EXPECT_FALSE(mhd->fv_method.reconstruction.has_value()); // the build's
    EXPECT_NO_THROW(check(*mhd));

    auto const differs = of(.02);
    plamn::input::dict::Reader refused{differs};
    EXPECT_THROW((void)plamn::input::dict::mhd(refused), std::runtime_error);

    Dict none;
    cppdict::add("simulation/name", std::string{"hybrid"}, none);
    plamn::input::dict::Reader hybrid{none};
    EXPECT_FALSE(plamn::input::dict::mhd(hybrid).has_value());

    Dict unscheduled; // MHD options without a scheme: refused by the check
    cppdict::add(fv + "heat_capacity_ratio", 1.4, unscheduled);
    plamn::input::dict::Reader no_scheme{unscheduled};
    auto const without = plamn::input::dict::mhd(no_scheme);
    ASSERT_TRUE(without.has_value());
    EXPECT_THROW(check(*without), std::runtime_error);

    // an enum's value out of its range: refused, not narrowed (257 would be Euler)
    for (auto const& [path, value] :
         {std::pair{a + "time_integrator_type", 257}, std::pair{fv + "hyper_mode", 256}})
    {
        auto wide = of(.01);
        cppdict::add(path, value, wide);
        plamn::input::dict::Reader narrowed{wide};
        EXPECT_THROW((void)plamn::input::dict::mhd(narrowed), std::runtime_error) << path;
    }
}

// not finite, or an fv_method choice without a name: refused
TEST(InputMhd, refused)
{
    using Scheme = plamn::MHDOpts::TimeIntegratorType;
    using R      = plamn::MHDOpts::ReconstructionType;
    Mhd const ok{.time_integrator = Scheme::TVDRK2};
    EXPECT_NO_THROW(check(ok));
    for (auto const bad : invalid_floats)
    {
        auto gamma  = ok;
        gamma.gamma = bad;
        EXPECT_THROW(check(gamma), std::runtime_error);
        auto eta        = ok;
        eta.resistivity = bad;
        EXPECT_THROW(check(eta), std::runtime_error);
        auto nu              = ok;
        nu.hyper_resistivity = bad;
        nu.hall              = true;
        EXPECT_THROW(check(nu), std::runtime_error);
    }
    for (auto const unnamed : {R::MHDOff, R::count})
    {
        auto fv                     = ok;
        fv.fv_method.reconstruction = unnamed;
        EXPECT_THROW(check(fv), std::runtime_error);
    }
}

// the MHD levels' initial state as pyphare writes it (pharein/initialize/mhd.py): each profile,
//  the vectors' components; check refuses any missing
TEST(InputDict, mhdState)
{
    std::string const m = "simulation/mhd_state/";
    std::vector<std::string> paths{m + "density/initializer", m + "pressure/initializer"};
    for (auto const* v : {"velocity", "magnetic"})
        for (auto const* c : {"x", "y", "z"})
            paths.push_back(m + v + "/initializer/" + c + "_component");
    Dict dict;
    cppdict::add(m + "name", std::string{"mhd_state"}, dict);
    for (auto const& path : paths)
        cppdict::add(path, plamn::initializer::InitFunction{Named{path}}, dict);
    plamn::input::dict::Reader reader{dict};
    auto const state = plamn::input::dict::mhd_state(reader);
    EXPECT_TRUE(reader.unread().empty());
    EXPECT_EQ(named(state.density), paths[0]);
    EXPECT_EQ(named(state.pressure), paths[1]);
    for (std::size_t c = 0; c < 3; ++c)
    {
        EXPECT_EQ(named(state.velocity[c]), paths[2 + c]);
        EXPECT_EQ(named(state.magnetic[c]), paths[5 + c]);
    }
    EXPECT_NO_THROW(check(state));

    auto partial        = state;
    partial.magnetic[1] = {};
    EXPECT_THROW(check(partial), std::runtime_error);
    Dict none;
    plamn::input::dict::Reader hybrid{none};
    EXPECT_THROW(check(plamn::input::dict::mhd_state(hybrid)), std::runtime_error);
}

TEST(InputDict, adaptiveSteps)
{
    Dict dict;
    cppdict::add("simulation/final_time", .05, dict);
    cppdict::add("simulation/time_step/mode", 1, dict);
    cppdict::add("simulation/time_step/cfl_wave", .4, dict);
    cppdict::add("simulation/time_step/level0_dt_shrink_max", 10, dict);
    plamn::input::dict::Reader reader{dict};
    auto const time = plamn::input::dict::time_stepper(reader); // checked
    EXPECT_TRUE(reader.unread().empty());
    ASSERT_EQ(time.steps.mode, Mode::adaptive);
    auto const& a = time.steps.get<Mode::adaptive>();
    EXPECT_EQ(a.cfl_wave, .4);
    EXPECT_EQ(a.cfl_particles, .5);
    EXPECT_EQ(a.level0_dt_shrink_max, 10);
    EXPECT_DOUBLE_EQ(time.final_time, .05);

    cppdict::add("simulation/time_step/cfl_wave", 0., dict);
    plamn::input::dict::Reader again{dict};
    EXPECT_THROW(plamn::input::dict::time_stepper(again), std::runtime_error);
}

// where std::cout goes: simulation/log, none the terminal, a name not one of them refused
TEST(InputFromDict, log)
{
    auto dict = dict_of("uniform");
    EXPECT_EQ(from_dict(dict).log, plamn::input::Log::cli);
    cppdict::add("simulation/log", std::string{"rank_files"}, dict);
    EXPECT_EQ(from_dict(dict).log, plamn::input::Log::rank_files);
    cppdict::add("simulation/log", std::string{"RANK_FILES"}, dict); // PHARE_LOG's spelling
    EXPECT_THROW((void)from_dict(dict), std::exception);
}

// a finer level's steps a coarser one's, and the moments at initialization: the input's
//  simulation/time_ratio (none: the ratio squared, 1 or above) and simulation/init_sync (true)
TEST(InputFromDict, levelSteps)
{
    auto dict = dict_of("uniform");
    auto sim  = from_dict(dict);
    EXPECT_FALSE(sim.time_ratio);
    EXPECT_TRUE(sim.init_sync);
    cppdict::add("simulation/time_ratio", 2, dict);
    cppdict::add("simulation/init_sync", false, dict);
    sim = resolved(from_dict(dict));
    EXPECT_EQ(sim.time_ratio, 2);
    EXPECT_FALSE(sim.init_sync);
    cppdict::add("simulation/time_ratio", 0, dict);
    EXPECT_THROW((void)resolved(from_dict(dict)), std::runtime_error);
}

TEST(InputFromDict, magneticBasis)
{
    auto dict            = dict_of("uniform");
    std::string const pi = "simulation/ions/pop0/particle_initializer/";
    cppdict::add(pi + "basis", std::string{"magnetic"}, dict);
    EXPECT_THROW(resolved(from_dict(dict)), std::runtime_error); // no magnetic profiles
    for (auto const* c : {"x", "y", "z"})
        cppdict::add(pi + "magnetic_" + c,
                     plamn::initializer::InitFunction{Named{pi + "magnetic_" + c}}, dict);
    cppdict::add(pi + "draws", std::string{"counter"}, dict);
    auto const pop = resolved(from_dict(dict)).ions.at(0);
    EXPECT_EQ(pop.basis, plamn::core::Basis::Magnetic);
    EXPECT_EQ(pop.draws, plamn::core::MaxwellianDraws::counter);
    EXPECT_EQ(named(pop.magnetic[2]), pi + "magnetic_z");
}

TEST(InputDict, externalField)
{
    using plamn::core::ExternalFieldType;
    using plamn::input::dict::Reader;
    std::string const e = "simulation/external_field/";
    auto const read     = [](Dict const& d) {
        Reader reader{d};
        auto ef = plamn::input::dict::external_field(reader, 2);
        EXPECT_TRUE(reader.unread().empty());
        return ef;
    };
    EXPECT_FALSE(read(Dict{}));
    Dict typeless; // an external field, its type not given: refused, not none
    cppdict::add("simulation/external_field/radius", .5, typeless);
    EXPECT_THROW(read(typeless), std::runtime_error);

    Dict dipole;
    cppdict::add(e + "type", static_cast<int>(ExternalFieldType::Dipole), dipole);
    for (auto const* c : {"x", "y"})
    {
        cppdict::add(e + "position/" + c, 1., dipole);
        cppdict::add(e + "moment/" + c, 2., dipole);
    }
    EXPECT_THROW(check(*read(dipole), 2), std::runtime_error); // no radius: 0 is explicit
    cppdict::add(e + "radius", 0., dipole);
    auto const ef = read(dipole);
    check(*ef, 2);
    EXPECT_EQ(ef->get<ExternalFieldType::Dipole>().moment, (std::vector<double>{2., 2.}));

    Dict user;
    cppdict::add(e + "type", static_cast<int>(ExternalFieldType::UserDefined), user);
    cppdict::add(e + "is_time_dependent", true, user);
    for (auto const* path : {"potential/", "potential_time_derivative/"})
        for (auto const* c : {"x", "y", "z"})
            cppdict::add(
                e + path + c,
                plamn::initializer::SpaceTimeFunction{[](plamn::initializer::Coordinates, double) {
                    return plamn::initializer::FunctionResult{};
                }},
                user);
    auto const potential = read(user)->get<ExternalFieldType::UserDefined>();
    EXPECT_TRUE(potential.potential[2]);
    ASSERT_TRUE(potential.time_derivative);
    EXPECT_TRUE((*potential.time_derivative)[0].python);
}

// constant steps: given values checked before any is derived from them; a positive span, however
//  short, keeps its steps; zero steps only for an empty one
TEST(InputTimeStepper, constantSteps)
{
    auto const constant = [](std::optional<double> const end, std::optional<double> const dt,
                             std::optional<int> const n) {
        return ConstantSteps{.final_time = end, .time_step = dt, .time_step_nbr = n};
    };
    auto const resolved = [](ConstantSteps const& in) { return constant_steps(in); };
    auto const steps    = [](TimeStepper const& t) { return t.steps.get<Mode::constant>(); };

    auto const tiny = resolved(constant({}, 1e-14, 10));
    EXPECT_EQ(steps(tiny).time_step_nbr, 10);
    EXPECT_DOUBLE_EQ(tiny.final_time, 1e-13);
    EXPECT_EQ(steps(resolved(constant(1e-13, {}, 10))).time_step_nbr, 10);

    auto const late = [&](double const dt) { // the two given kept, final_time derived
        auto t       = constant({}, dt, 10);
        t.start_time = 1;
        return resolved(t);
    };
    EXPECT_EQ(steps(late(1e-16)).time_step_nbr, 10);
    EXPECT_EQ(steps(late(1e-17)).time_step_nbr, 10);
    EXPECT_EQ(steps(late(1e-17)).time_step, 1e-17);

    auto const empty = resolved(constant(0., .1, {}));
    EXPECT_EQ(steps(empty).time_step_nbr, 0);
    EXPECT_EQ(steps(resolved(constant(0., {}, 0))).time_step_nbr, 0);

    EXPECT_THROW(resolved(constant(1., 0., {})), std::runtime_error);
    EXPECT_THROW(resolved(constant(1., {}, 0)), std::runtime_error);
    EXPECT_THROW(resolved(constant(0., {}, 10)), std::runtime_error);
    EXPECT_THROW(resolved(constant(1., -.1, -10)), std::runtime_error);
    EXPECT_THROW(resolved(constant(1., std::nan(""), {})), std::runtime_error);
    EXPECT_THROW(resolved(constant(1e300, 1e-300, {})), std::runtime_error);
    EXPECT_THROW(resolved(constant({}, 1e308, 2)), std::runtime_error); // final_time inf
    EXPECT_NO_THROW(resolved(constant(1e308, {}, 1)));                  // one step of 1e308
    auto const at = [&](double const start, std::optional<double> const end,
                        std::optional<double> const dt, std::optional<int> const n) {
        auto t       = constant(end, dt, n);
        t.start_time = start;
        return t;
    };
    EXPECT_THROW(resolved(at(-1e308, 1e308, {}, 2)), std::runtime_error); // the span past a double
    EXPECT_THROW(resolved(at(1e12, 1e12 + 1, 1, 1000)), std::runtime_error); // 1 is not 1000
    EXPECT_NO_THROW(resolved(at(1e12, 1e12 + 1000, 1, 1000)));
    auto const near = resolved(constant(.10000005, .1, {})); // off the grid: final_time moved
    EXPECT_EQ(steps(near).time_step_nbr, 1);
    auto const& n = steps(near); // the same answer again from all three
    EXPECT_NO_THROW(resolved({.final_time    = near.final_time,
                              .time_step     = n.time_step,
                              .time_step_nbr = n.time_step_nbr}));

    EXPECT_THROW(resolved(constant(1e308, 1e308, 2)), std::runtime_error);   // span past a double
    EXPECT_THROW(resolved(at(-1e308, 1e308, 1e308, 1)), std::runtime_error); // duration past one
    EXPECT_NO_THROW(resolved(constant(1e308, 1e308, 1)));                    // one step, fine
    EXPECT_THROW(resolved(at(1e308, std::numeric_limits<double>::max(), 7.976932146316371e307, {})),
                 std::runtime_error); // on the grid past a double
    EXPECT_THROW(resolved(constant(1e-323, {}, 3)), std::runtime_error); // no step spans it
}

// refinement boxes: the levels given, L0 on, below max_nbr_levels (nbr_levels not needed)
TEST(InputDict, refinementBoxes)
{
    Dict dict;
    std::string const a = "simulation/AMR/";
    cppdict::add(a + "max_nbr_levels", 2, dict);
    cppdict::add(a + "refinement/boxes/L0/nbr_boxes", 1, dict);
    cppdict::add(a + "refinement/boxes/L0/B0/lower/x", 4, dict);
    cppdict::add(a + "refinement/boxes/L0/B0/upper/x", 9, dict);
    plamn::input::dict::Reader reader{dict};
    auto const amr = plamn::input::dict::amr(reader, 1);
    EXPECT_TRUE(reader.unread().empty());
    ASSERT_TRUE(amr.refinement.holds<damn::input::Refinement::boxes>());
    auto const& levels = amr.refinement.get<damn::input::Refinement::boxes>().levels;
    ASSERT_EQ(levels.size(), 1u);
    ASSERT_EQ(levels[0].size(), 1u);
    EXPECT_EQ(levels[0][0].lower, std::vector<int>{4});
    EXPECT_EQ(levels[0][0].upper, std::vector<int>{9});

    cppdict::add(a + "refinement/tagging/threshold", .01, dict); // tagging, no method given
    plamn::input::dict::Reader tagged{dict};
    auto const tagging = plamn::input::dict::amr(tagged, 1);
    ASSERT_TRUE(tagging.refinement.holds<damn::input::Refinement::tagging>());
    EXPECT_EQ(tagging.refinement.get<damn::input::Refinement::tagging>().threshold, .01);
}

// simulation/dimension: the simulator's if not given, and if given, the simulator's
TEST(InputFromDict, dimension)
{
    auto const without = dict_of("uniform", "simulation/dimension");
    EXPECT_THROW(from_dict(without), std::runtime_error);
    EXPECT_EQ(from_dict(without, 2).grid.cells.size(), 2u);
    EXPECT_EQ(from_dict(dict_of("uniform"), 2).grid.cells.size(), 2u);
    EXPECT_THROW(from_dict(dict_of("uniform"), 1), std::runtime_error);
    EXPECT_THROW(from_dict(without, 5), std::runtime_error); // before "xyz"[4]
    auto five = dict_of("uniform", "simulation/dimension");
    cppdict::add("simulation/dimension", 5, five);
    EXPECT_THROW(from_dict(five), std::runtime_error);
}

// every member of a simulation in its schema, the external field and electrons too
TEST(InputSimulation, fields)
{
    Simulation sim;
    std::vector<std::string> names;
    std::apply([&](auto const&... kv) { (names.emplace_back(kv.name), ...); },
               Simulation::fields(sim));
    for (auto const* name : {"external_field", "electrons"})
        EXPECT_NE(std::ranges::find(names, name), names.end()) << name;
}

TEST(InputFromDict, refused)
{
    auto dict = dict_of("uniform");
    cppdict::add("simulation/electrons/pressure_closure/name", std::string{"polytropic"}, dict);
    EXPECT_THROW(from_dict(dict), std::runtime_error);

    auto missing = dict_of("uniform"); // pop1 not given
    cppdict::add("simulation/ions/nbrPopulations", std::size_t{2}, missing);
    EXPECT_THROW(from_dict(missing), std::runtime_error);

    auto inconsistent = dict_of("uniform"); // three time keys, not one simulation
    cppdict::add("simulation/final_time", .5, inconsistent);
    EXPECT_THROW(resolved(from_dict(inconsistent)), std::runtime_error);
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
