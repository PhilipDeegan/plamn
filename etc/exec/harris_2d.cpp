// a C++ input: the 2D Harris of tst/plamn/python/test_hybrid_refinement.py (two current sheets,
//  each perturbed by an X point) built as input::Simulation, profiles as functions of (x, y), run
//  to its final time with no Python (doc/simulator/run.md). Its own build:
//
//    mkn build -p exec_harris_2d -dKOqa "-O3 -march=native" -t 4 -x res/mkn/mpi
//    mpirun -n 2 bin/exec_harris_2d/exec_harris_2d [--steps N] [--levels L] [--cells X Y]
//                                                    [--pools P] [--threads T]
//                                                    [--finer F] [--coarse C]
//                                                    [--dump DIR] [--dump-every N]
//
//  --levels 1: level 0 only, else tagging on B up to L levels. --pools, --threads: each rank's
//  thread pools and a pool's threads (input::Execution's threading). --finer, --coarse: the work
//  groups' threads (input::Execution's groups, none by default; --coarse needs --finer).
//  --dump: B and the protons' density over every level every --dump-every steps (10), a JSON
//  file a dump, DIR/<step>.json (level_fields_json.hpp)

#include "plamn/input/profiles.hpp"
#include "plamn/input/simulation.hpp"

#include "plamn/simulator/run.hpp"
#include "plamn/simulator/simulator_def.hpp"

#include "etc/exec/level_fields_json.hpp"

#include "damn/comm/broadcast.hpp"
#include "damn/comm/comm.hpp"
#include "damn/session.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace
{

auto const session = damn::make_session(); // damn's threads' statics, joined at exit

auto constexpr opts = plamn::SimOpts{.dimension = 2, .interp_order = 1};

struct Args
{
    int steps = 10, levels = 2, cells_x = 100, cells_y = 100;
    std::size_t pools = 1, threads = 1, finer = 0, coarse = 0, dump_every = 10;
    std::string dump{};
};

std::array<std::string, 4> const dumped = {"EM_B_x", "EM_B_y", "EM_B_z", "protons_density"};

Args args_of(int const argc, char** const argv)
{
    Args a;
    auto const value = [&](int& i) -> std::string {
        if (++i >= argc)
            throw std::runtime_error(std::string{argv[i - 1]} + ": a value");
        return argv[i];
    };
    // a count: a whole number, 0 or more (std::stoul takes "-1" as the largest)
    auto const count = [&](int& i) -> std::size_t {
        auto const s = value(i);
        if (s.empty() or s.find_first_not_of("0123456789") != std::string::npos)
            throw std::runtime_error(std::string{argv[i - 1]} + ": a whole number, not " + s);
        return std::stoul(s);
    };
    for (int i = 1; i < argc; ++i)
    {
        std::string_view const arg{argv[i]};
        if (arg == "--steps")
            a.steps = std::stoi(value(i));
        else if (arg == "--levels")
            a.levels = std::stoi(value(i));
        else if (arg == "--cells")
        {
            a.cells_x = std::stoi(value(i));
            a.cells_y = std::stoi(value(i));
        }
        else if (arg == "--pools")
            a.pools = count(i);
        else if (arg == "--threads")
            a.threads = count(i);
        else if (arg == "--finer")
            a.finer = count(i);
        else if (arg == "--coarse")
            a.coarse = count(i);
        else if (arg == "--dump")
            a.dump = value(i);
        else if (arg == "--dump-every")
            a.dump_every = count(i);
        else
            throw std::runtime_error("unknown argument " + std::string{arg});
    }
    // level 0's group is beside the finer levels' (execution.groups): none without them
    if (a.coarse > 0 and a.finer == 0)
        throw std::runtime_error("--coarse needs --finer");
    if (a.dump_every == 0)
        throw std::runtime_error("--dump-every: 1 or more");
    return a;
}

plamn::input::Simulation harris(Args const& a)
{
    using namespace plamn::input;
    double const dl = .4, L = .5;
    double const Lx = a.cells_x * dl, Ly = a.cells_y * dl;

    Simulation sim{.grid = {.cells = {a.cells_x, a.cells_y}, .dl = {dl, dl}},
                   // pyphare's defaults where the Python input gives none: patches of 3 to 25
                   //  cells, a nesting buffer of 1, tagging on B at 0.1, load balancing on
                   .amr            = {.max_nbr_levels      = a.levels,
                                      .smallest_patch_size = {3},
                                      .largest_patch_size  = {25},
                                      .nesting_buffer      = {1}},
                   .time_stepper   = constant_steps({.time_step = .005, .time_step_nbr = a.steps}),
                   .models         = {Model::hybrid},
                   .max_mhd_level  = 0,
                   .load_balancing = LoadBalancing{},
                   .ohm            = {.resistivity = .001, .hyper_resistivity = .002}};
    if (a.levels > 1)
        sim.amr.refinement.set<damn::input::Refinement::tagging>(
            {.threshold = .1, .quantities = {{.name = "B", .threshold = .1}}});
    sim.boundaries.x = sim.boundaries.y // periodic: no face declares a boundary
        = {.lower = Boundary{}, .upper = Boundary{}};
    sim.execution.threading     = {.pools = a.pools, .threads_per_pool = a.threads};
    sim.execution.groups.finer  = a.finer;
    sim.execution.groups.coarse = a.coarse;

    auto const sheets = [=](double const y) {
        return 1 / std::pow(std::cosh((y - Ly * .3) / L), 2)
               + 1 / std::pow(std::cosh((y - Ly * .7) / L), 2);
    };
    auto const S
        = [=](double const y, double const y0) { return .5 * (1 + std::tanh((y - y0) / L)); };
    auto const density = [=](double, double const y) { return .4 + sheets(y); };
    auto const bx      = [=](double const x, double const y) {
        double const x0 = x - .5 * Lx, y1 = y - .3 * Ly, y2 = y - .7 * Ly;
        return -1 + 2 * (S(y, Ly * .3) - S(y, Ly * .7)) - .2 * y1 * std::exp(-(x0 * x0 + y1 * y1))
               + .2 * y2 * std::exp(-(x0 * x0 + y2 * y2));
    };
    auto const by = [=](double const x, double const y) {
        double const x0 = x - .5 * Lx, y1 = y - .3 * Ly, y2 = y - .7 * Ly;
        return .2 * x0 * std::exp(-(x0 * x0 + y1 * y1)) - .2 * x0 * std::exp(-(x0 * x0 + y2 * y2));
    };
    auto const vth = [=](double const x, double const y) {
        double const b = bx(x, y), c = by(x, y);
        return std::sqrt((.7 - .5 * (b * b + c * c)) / density(x, y));
    };

    sim.electromag.magnetic = {profile(bx), profile(by), constant(0)};
    Population protons{.name = "protons", .nbr_part_per_cell = 20, .seed = 12334};
    protons.density          = profile(density);
    protons.bulk_velocity    = {constant(0), constant(0), constant(0)};
    protons.thermal_velocity = {profile(vth), profile(vth), profile(vth)};
    sim.ions.push_back(std::move(protons));
    sim.electrons.set<Closure::isothermal>({.Te = 0});
    return sim;
}

} // namespace


int main(int argc, char** argv)
{
    damn::comm::init(argc, argv);
    int status = EXIT_SUCCESS;
    try
    {
        auto const a = args_of(argc, argv);
        if (!a.dump.empty()) // rank 0 makes it, every rank learns whether it could
        {
            std::error_code error;
            if (damn::comm::rank() == 0)
                std::filesystem::create_directories(a.dump, error);
            int made = !error;
            damn::comm::broadcast(made);
            if (!made)
                throw std::runtime_error("--dump: cannot make " + a.dump);
        }
        std::size_t step = 0;
        auto const times = plamn::run<opts>(harris(a), [&](auto& simulator) {
            if (!a.dump.empty() and ++step % a.dump_every == 0)
                plamn::exec::write_level_fields(simulator, dumped,
                                                a.dump + "/" + std::to_string(step) + ".json");
        });
        if (damn::comm::rank() == 0)
            std::cout << "harris_2d: " << a.cells_x << "x" << a.cells_y << ", " << times.n_steps
                      << " steps, up to " << a.levels << " levels, " << damn::comm::size()
                      << " ranks x " << a.pools << " pools x " << a.threads
                      << " threads: initialize " << times.initialize << " s, steps " << times.steps
                      << " s\n";
        if (damn::comm::rank() == 0)
            for (std::size_t ln = 0; ln < times.particles.size(); ++ln)
                std::cout << "  level " << ln << ": " << times.particles[ln] << " particles\n";
    }
    catch (std::exception const& e)
    {
        std::cerr << "harris_2d: " << e.what() << '\n';
        status = EXIT_FAILURE;
    }
    damn::comm::finalize();
    return status;
}
