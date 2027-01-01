// a C++ input: a 1D fully kinetic plasma, protons and electrons (mass ratio 25, c/V_A 10) in a
//  uniform B along x, neutral, the electrons' bulk velocity along x rippled (a Langmuir
//  oscillation), built as input::Simulation with its profiles as C++ functions of x and run to
//  its final time with no Python (doc/simulator/run.md). The ripple's E_x mode oscillates at
//  the plasma frequency, sqrt(omega_pe^2 + omega_pi^2 + 3 k^2 v_the^2) (the leapfrog's,
//  sin(w dt / 2) = w_p dt / 2): measured from its zero crossings, the run fails 3% off it.
//  Its own build:
//
//    mkn build -p exec_fk_1d -dKOqa "-O3 -march=native" -t 4 -x res/mkn/mpi
//    mpirun -n 2 bin/exec_fk_1d/exec_fk_1d [--steps N] [--cells X] [--ppc P] [--pools P]
//                                          [--threads T] [--series PATH]
//
//  --pools, --threads: each rank's thread pools and a pool's threads (input::Execution's
//  threading); the initialization's patches run on the pools. --series: the E_x mode's
//  projections a step each, its measured and expected frequencies, as JSON into PATH (plots:
//  etc/showcase)

#include "plamn/input/fully_kinetic.hpp"
#include "plamn/input/profiles.hpp"
#include "plamn/input/simulation.hpp"

#include "plamn/simulator/run.hpp"
#include "plamn/simulator/simulator_def.hpp"

#include "damn/comm/comm.hpp"
#include "damn/session.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{

auto const session = damn::make_session(); // damn's threads' statics, joined at exit

auto constexpr opts = plamn::SimOpts{.dimension = 1, .interp_order = 1, .fully_kinetic = true};

double constexpr c_over_va = 10, electron_mass = 1. / 25, electron_vth = .9, dl = .05, dt = .002,
                 ripple_velocity = .05;

struct Args
{
    int steps = 600, cells = 200, ppc = 100;
    std::size_t pools = 1, threads = 1;
    std::string series{};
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
        else if (arg == "--series")
            a.series = value(i);
        else
            throw std::runtime_error("unknown argument " + std::string{arg});
    }
    return a;
}

plamn::input::Simulation langmuir(Args const& a)
{
    using namespace plamn::input;
    // dx 0.05 d_i (2.8 Debye lengths); dt: light CFL 0.4, omega_p dt 0.1
    double const Lx = a.cells * dl;

    Simulation sim{.grid          = {.cells = {a.cells}, .dl = {dl}},
                   .amr           = {.max_nbr_levels      = 1,
                                     .smallest_patch_size = {10},
                                     .largest_patch_size  = {25},
                                     .nesting_buffer      = {1}},
                   .time_stepper  = constant_steps({.time_step = dt, .time_step_nbr = a.steps}),
                   .models        = {Model::fully_kinetic},
                   .max_mhd_level = 0};
    sim.fully_kinetic       = FullyKinetic{.c_over_va = c_over_va, .current_filter_passes = 1};
    sim.boundaries.x        = {.lower = Boundary{}, .upper = Boundary{}}; // periodic
    sim.execution.threading = {.pools = a.pools, .threads_per_pool = a.threads};
    sim.electromag.magnetic = {constant(1), constant(0), constant(0)};

    auto const k      = 2 * std::numbers::pi / Lx;
    auto const ripple = [=](double const x) { return ripple_velocity * std::sin(k * x); };

    Population protons{.name = "protons", .nbr_part_per_cell = a.ppc, .seed = 1337};
    protons.density          = constant(1);
    protons.bulk_velocity    = {constant(0), constant(0), constant(0)};
    protons.thermal_velocity = {constant(.1), constant(.1), constant(.1)};
    sim.ions.push_back(std::move(protons));

    Population electrons{.name              = "thermal_electrons",
                         .mass              = electron_mass,
                         .charge            = -1,
                         .nbr_part_per_cell = a.ppc,
                         .seed              = 7};
    electrons.density       = constant(1);
    electrons.bulk_velocity = {profile(ripple), constant(0), constant(0)};
    electrons.thermal_velocity
        = {constant(electron_vth), constant(electron_vth), constant(electron_vth)};
    sim.ions.push_back(std::move(electrons));
    return sim;
}

// the E_x mode's projections on sin(kx) and cos(kx), a step each
struct Mode
{
    double k = 0, dx = 0;
    std::vector<double> sin_part{}, cos_part{};

    void operator()(auto& simulator)
    {
        auto const Ex = simulator.level_values("EM_E_x"); // dual: at (i + 1/2) dx
        double s = 0, c = 0;
        for (std::size_t i = 0; i < Ex.size(); ++i)
        {
            auto const x = (static_cast<double>(i) + .5) * dx;
            s += Ex[i] * std::sin(k * x);
            c += Ex[i] * std::cos(k * x);
        }
        sin_part.push_back(s);
        cos_part.push_back(c);
    }

    // from the larger part's zero crossings (linear between steps), the first to the last
    double omega() const
    {
        if (sin_part.empty())
            throw std::runtime_error("no step taken: run longer");
        auto const peak = [](auto const& v) {
            return std::abs(std::ranges::max(v, {}, [](double x) { return std::abs(x); }));
        };
        auto const& v = peak(sin_part) > peak(cos_part) ? sin_part : cos_part;
        std::vector<double> crossings;
        for (std::size_t i = 1; i < v.size(); ++i)
            if ((v[i - 1] < 0) != (v[i] < 0))
                crossings.push_back((static_cast<double>(i) - v[i] / (v[i] - v[i - 1])) * dt);
        if (crossings.size() < 3)
            throw std::runtime_error("the E_x mode crossed 0 under 3 times: run longer");
        return std::numbers::pi * static_cast<double>(crossings.size() - 1)
               / (crossings.back() - crossings.front());
    }

    void write(std::string const& path, double const omega, double const expected) const
    {
        std::ofstream out{path};
        if (!out)
            throw std::runtime_error("cannot write " + path);
        out.precision(std::numeric_limits<double>::max_digits10);
        auto const array = [&](std::vector<double> const& v) {
            out << '[';
            for (std::size_t i = 0; i < v.size(); ++i)
                out << (i ? "," : "") << v[i];
            out << ']';
        };
        out << "{\"dt\":" << dt << ",\"k\":" << k << ",\"omega\":" << omega
            << ",\"expected\":" << expected << ",\"sin\":";
        array(sin_part);
        out << ",\"cos\":";
        array(cos_part);
        out << "}\n";
    }
};

// the cold leapfrog's plasma frequency, with the thermal (Bohm-Gross) correction
double expected_omega(double const k)
{
    auto const w2
        = c_over_va * c_over_va * (1 + 1 / electron_mass) + 3 * k * k * electron_vth * electron_vth;
    return 2 / dt * std::asin(std::sqrt(w2) * dt / 2);
}

} // namespace


int main(int argc, char** argv)
{
    damn::comm::init(argc, argv);
    int status = EXIT_SUCCESS;
    try
    {
        auto const a = args_of(argc, argv);
        Mode mode{.k = 2 * std::numbers::pi / (a.cells * dl), .dx = dl};
        auto const times    = plamn::run<opts>(langmuir(a), [&](auto& sim) { mode(sim); });
        auto const omega    = mode.omega();
        auto const expected = expected_omega(mode.k);
        if (damn::comm::rank() == 0)
            std::cout << "fk_1d: " << a.cells << " cells, " << times.n_steps << " steps, "
                      << damn::comm::size() << " ranks x " << a.pools << " pools x " << a.threads
                      << " threads: initialize " << times.initialize << " s, steps " << times.steps
                      << " s, " << times.particles.at(0) << " particles; omega " << omega
                      << ", expected " << expected << '\n';
        if (!a.series.empty() and damn::comm::rank() == 0)
            mode.write(a.series, omega, expected);
        if (std::abs(omega / expected - 1) > .03)
            throw std::runtime_error("the Langmuir frequency is off by more than 3%");
    }
    catch (std::exception const& e)
    {
        std::cerr << "fk_1d: " << e.what() << '\n';
        status = EXIT_FAILURE;
    }
    damn::comm::finalize();
    return status;
}
