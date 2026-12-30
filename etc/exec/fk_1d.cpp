// a C++ input: a 1D fully kinetic plasma, protons and electrons (mass ratio 25, c/V_A 10) in a
//  uniform B along x, the electrons' density rippled by a percent (a Langmuir oscillation),
//  built as input::Simulation with its profiles as C++ functions of x and run to its final
//  time with no Python (doc/simulator/run.md). Its own build:
//
//    mkn build -p exec_fk_1d -dKOqa "-O3 -march=native" -t 4 -x res/mkn/mpi
//    mpirun -n 2 bin/exec_fk_1d/exec_fk_1d [--steps N] [--cells X] [--ppc P] [--pools P]
//                                          [--threads T]
//
//  --pools, --threads: each rank's thread pools and a pool's threads (input::Execution's
//  threading); the initialization's patches run on the pools

#include "plamn/input/fully_kinetic.hpp"
#include "plamn/input/profiles.hpp"
#include "plamn/input/simulation.hpp"

#include "plamn/simulator/run.hpp"
#include "plamn/simulator/simulator_def.hpp"

#include "damn/comm/comm.hpp"
#include "damn/session.hpp"

#include <cmath>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace
{

auto const session = damn::make_session(); // damn's threads' statics, joined at exit

auto constexpr opts = plamn::SimOpts{.dimension = 1, .interp_order = 1, .fully_kinetic = true};

struct Args
{
    int steps = 100, cells = 200, ppc = 50;
    std::size_t pools = 1, threads = 1;
};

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
        else if (arg == "--cells")
            a.cells = std::stoi(value(i));
        else if (arg == "--ppc")
            a.ppc = std::stoi(value(i));
        else if (arg == "--pools")
            a.pools = count(i);
        else if (arg == "--threads")
            a.threads = count(i);
        else
            throw std::runtime_error("unknown argument " + std::string{arg});
    }
    return a;
}

plamn::input::Simulation langmuir(Args const& a)
{
    using namespace plamn::input;
    // dx 0.05 d_i; dt under the light bound (dx / c = 0.005) and 2 / omega_pe (0.04)
    double const dl = .05, Lx = a.cells * dl;

    Simulation sim{.grid          = {.cells = {a.cells}, .dl = {dl}},
                   .amr           = {.max_nbr_levels      = 1,
                                     .smallest_patch_size = {10},
                                     .largest_patch_size  = {25},
                                     .nesting_buffer      = {1}},
                   .time_stepper  = constant_steps({.time_step = .002, .time_step_nbr = a.steps}),
                   .models        = {Model::fully_kinetic},
                   .max_mhd_level = 0};
    sim.fully_kinetic       = FullyKinetic{.c_over_va = 10, .current_filter_passes = 1};
    sim.boundaries.x        = {.lower = Boundary{}, .upper = Boundary{}}; // periodic
    sim.execution.threading = {.pools = a.pools, .threads_per_pool = a.threads};
    sim.electromag.magnetic = {constant(1), constant(0), constant(0)};

    auto const k      = 2 * std::numbers::pi / Lx;
    auto const ripple = [=](double const x) { return 1 + .01 * std::cos(k * x); };

    Population protons{.name = "protons", .nbr_part_per_cell = a.ppc, .seed = 1337};
    protons.density          = constant(1);
    protons.bulk_velocity    = {constant(0), constant(0), constant(0)};
    protons.thermal_velocity = {constant(.1), constant(.1), constant(.1)};
    sim.ions.push_back(std::move(protons));

    Population electrons{
        .name = "thermal_electrons", .mass = 1. / 25, .charge = -1, .nbr_part_per_cell = a.ppc, .seed = 7};
    electrons.density          = profile(ripple);
    electrons.bulk_velocity    = {constant(0), constant(0), constant(0)};
    electrons.thermal_velocity = {constant(2), constant(2), constant(2)};
    sim.ions.push_back(std::move(electrons));
    return sim;
}

} // namespace


int main(int argc, char** argv)
{
    damn::comm::init(argc, argv);
    int status = EXIT_SUCCESS;
    try
    {
        auto const a     = args_of(argc, argv);
        auto const times = plamn::run<opts>(langmuir(a));
        if (damn::comm::rank() == 0)
            std::cout << "fk_1d: " << a.cells << " cells, " << times.n_steps << " steps, "
                      << damn::comm::size() << " ranks x " << a.pools << " pools x " << a.threads
                      << " threads: initialize " << times.initialize << " s, steps " << times.steps
                      << " s, " << times.particles.at(0) << " particles\n";
    }
    catch (std::exception const& e)
    {
        std::cerr << "fk_1d: " << e.what() << '\n';
        status = EXIT_FAILURE;
    }
    damn::comm::finalize();
    return status;
}
