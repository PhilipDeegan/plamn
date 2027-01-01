// a fully kinetic build's simulator: a restart continues the run that wrote it, per particle layout

#include "plamn/core/data/particles/particles_def.hpp"

#include "plamn/input/fully_kinetic.hpp"
#include "plamn/input/profiles.hpp"
#include "plamn/input/simulation.hpp"
#include "plamn/restarts/paths.hpp"

#include "plamn/simulator/simulator.hpp"
#include "plamn/simulator/simulator_def.hpp"

#include "damn/comm/comm.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace plamn
{
namespace
{
    double constexpr dt = .002, dl = .05;
    int constexpr cells = 40;

    // protons and electrons, the electrons' bulk velocity rippled (etc/exec/fk_1d.cpp's, smaller)
    input::Simulation langmuir(std::string const& dir)
    {
        using namespace input;
        Simulation sim{.grid          = {.cells = {cells}, .dl = {dl}},
                       .amr           = {.max_nbr_levels      = 1,
                                         .smallest_patch_size = {10},
                                         .largest_patch_size  = {10},
                                         .nesting_buffer      = {1}},
                       .time_stepper  = constant_steps({.time_step = dt, .time_step_nbr = 20}),
                       .models        = {Model::fully_kinetic},
                       .max_mhd_level = 0};
        sim.fully_kinetic       = FullyKinetic{.c_over_va = 10, .current_filter_passes = 1};
        sim.boundaries.x        = {.lower = Boundary{}, .upper = Boundary{}}; // periodic
        sim.electromag.magnetic = {constant(1), constant(0), constant(0)};
        sim.restarts.dir        = dir;
        sim.restarts.timestamps = {5 * dt};

        auto const k = 2 * std::numbers::pi / (cells * dl);
        Population protons{.name = "protons", .nbr_part_per_cell = 20, .seed = 1337};
        protons.density          = constant(1);
        protons.bulk_velocity    = {constant(0), constant(0), constant(0)};
        protons.thermal_velocity = {constant(.1), constant(.1), constant(.1)};
        sim.ions.push_back(std::move(protons));

        Population electrons{.name              = "thermal_electrons",
                             .mass              = 1. / 25,
                             .charge            = -1,
                             .nbr_part_per_cell = 20,
                             .seed              = 7};
        electrons.density       = constant(1);
        electrons.bulk_velocity = {profile([=](double const x) { return .05 * std::sin(k * x); }),
                                   constant(0), constant(0)};
        electrons.thermal_velocity = {constant(.9), constant(.9), constant(.9)};
        sim.ions.push_back(std::move(electrons));
        return sim;
    }

    static constexpr std::array compared{"EM_E_x",
                                         "EM_E_y",
                                         "EM_B_y",
                                         "EM_B_z",
                                         "protons_chargeDensity",
                                         "thermal_electrons_chargeDensity",
                                         "thermal_electrons_flux_x"};

    // 5 steps, a restart written, 5 more; the restart loaded and run 5 steps: the same fields
    template<auto opts>
    void restart_continues_the_run(std::string const& name)
    {
        std::string const dir = ::testing::TempDir() + name;
        Simulator<opts> first{langmuir(dir)};
        first.initialize();
        for (std::size_t i = 0; i < 5; ++i)
            first.advance();
        auto const t_write = first.currentTime();
        ASSERT_TRUE(first.dump_restarts(t_write, dt));
        for (std::size_t i = 0; i < 5; ++i)
            first.advance();

        auto from               = langmuir(dir);
        from.restarts.load_path = restarts::restart_dir_for_time(dir, t_write);
        Simulator<opts> second{std::move(from)};
        second.initialize();
        EXPECT_DOUBLE_EQ(second.currentTime(), t_write);
        for (std::size_t i = 0; i < 5; ++i)
            second.advance();
        for (auto const* q : compared)
        {
            auto const a = first.level_values(q), b = second.level_values(q);
            ASSERT_EQ(a.size(), b.size()) << q;
            double max = 0, scale = 0;
            for (std::size_t i = 0; i < a.size(); ++i)
            {
                max   = std::max(max, std::abs(a[i] - b[i]));
                scale = std::max(scale, std::abs(a[i]));
            }
            std::cout << name << " " << q << ": max difference " << max << " of " << scale << "\n";
            EXPECT_LE(max, 1e-12 * std::max(1., scale)) << q;
        }
    }
} // namespace

TEST(SimulatorFullyKinetic, restartContinuesTheRunAoSMapped)
{
    restart_continues_the_run<SimOpts{.dimension = 1, .interp_order = 1, .fully_kinetic = true}>(
        "plamn_fk_restarts_aosmapped");
}

TEST(SimulatorFullyKinetic, restartContinuesTheRunSoAChunked)
{
    restart_continues_the_run<SimOpts{.dimension     = 1,
                                      .interp_order  = 1,
                                      .layout_mode   = core::LayoutMode::SoAChunked,
                                      .fully_kinetic = true}>("plamn_fk_restarts_soachunked");
}

} // namespace plamn


int main(int argc, char** argv)
{
    damn::comm::init(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    int const result = RUN_ALL_TESTS();
    damn::comm::finalize();
    return result;
}
