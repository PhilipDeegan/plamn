#ifndef PLAMN_SIMULATOR_RUN_HPP
#define PLAMN_SIMULATOR_RUN_HPP

// a simulation run to its final time from C++ alone (doc/simulator/run.md): no Python, no dict,
//  the input a C++ input file builds (etc/exec). MPI and damn's session are the caller's: its
//  main starts them before and ends them after

#include "plamn/input/simulation.hpp"

#include "plamn/simulator/simulator.hpp"

#include <chrono>
#include <cstddef>
#include <utility>
#include <vector>

namespace plamn
{

// what a run took: the initialization's and the steps' wall time, in seconds, the steps, and
//  the hierarchy at the end: its levels and each level's particles over every rank
struct RunTimes
{
    double initialize   = 0;
    double steps        = 0;
    std::size_t n_steps = 0;
    std::vector<std::size_t> particles{}; // per level
};

// the simulator of opts made from input, initialized, then advanced until finished;
//  after_step(simulator) after each step (collective calls in it: every rank's)
template<auto opts>
RunTimes run(input::Simulation input, auto&& after_step);
template<auto opts>
RunTimes run(input::Simulation input);

} // namespace plamn


namespace plamn
{

template<auto opts>
RunTimes run(input::Simulation input)
{
    return run<opts>(std::move(input), [](auto&) {});
}

template<auto opts>
RunTimes run(input::Simulation input, auto&& after_step)
{
    using clock        = std::chrono::steady_clock;
    auto const seconds = [](auto const from, auto const to) {
        return std::chrono::duration<double>(to - from).count();
    };

    RunTimes times;
    auto const start = clock::now();
    Simulator<opts> simulator{std::move(input)};
    simulator.initialize();
    auto const initialized = clock::now();
    while (!simulator.finished())
    {
        simulator.advance();
        ++times.n_steps;
        after_step(simulator);
    }
    times.initialize = seconds(start, initialized);
    times.steps      = seconds(initialized, clock::now());
    for (std::size_t ln = 0; ln < simulator.n_levels(); ++ln) // collective
        if constexpr (Simulator<opts>::Models_t::fk_on)
            times.particles.push_back(simulator.total_particle_count(ln));
        else if constexpr (Simulator<opts>::Models_t::hybrid_on) // an MHD level's: none
            times.particles.push_back(
                simulator.models().is_mhd(ln) ? 0 : simulator.total_particle_count(ln));
        else
            times.particles.push_back(0);
    return times;
}

} // namespace plamn

#endif /* PLAMN_SIMULATOR_RUN_HPP */
