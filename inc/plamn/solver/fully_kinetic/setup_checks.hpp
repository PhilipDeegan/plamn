#ifndef PLAMN_SOLVER_FULLY_KINETIC_SETUP_CHECKS_HPP
#define PLAMN_SOLVER_FULLY_KINETIC_SETUP_CHECKS_HPP

// what the explicit scheme can run, from the input's profiles at the cell centres of level 0
//  (units: B0, n0, V_A, d_i, 1/Omega_ci; a species' plasma frequency (c/V_A) |q| sqrt(n/m), its
//  cyclotron frequency |q| B / m, its Debye length v_th / omega_p). Errors: no solution for E,
//  or unstable; warnings (rank 0, stderr): inaccurate (doc/solver/fully_kinetic/advance.md)

#include "plamn/core/data/ions/particle_initializers/maxwellian_def.hpp"
#include "plamn/core/data/ions/particle_initializers/maxwellian_spec.hpp"

#include "plamn/solver/fully_kinetic/level.hpp"

#include "plamn/input/fully_kinetic.hpp"
#include "plamn/input/population.hpp"
#include "plamn/input/simulation.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/def.hpp"
#include "damn/comm/reduce.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/coordinates.hpp"

#include "mkn/kul/std/array.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <format>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace plamn::solver::fully_kinetic
{
struct SetupLimits
{
    double net_charge            = 1e-6; // max |sum q n| over max sum |q| n
    double accurate_plasma_dt    = .2;   // omega_p dt
    double accurate_cyclotron_dt = .3;   // Omega_c dt
    double dx_over_debye         = 3;    // the lightest species'
    double speed_over_light      = .3;   // (|v_bulk| + 3 v_th) / c: the pusher is not relativistic
};

// every rank (collective): throws on an error, warns on rank 0
template<auto opts>
void check_setup(FKLevel<opts> level, input::Simulation const& sim, double dt,
                 SetupLimits const& limits = {});

} // namespace plamn::solver::fully_kinetic


namespace plamn::solver::fully_kinetic::detail
{
// per population, the maxima over the local cells of: its |v_bulk| per direction and
//  |v_bulk| + tail v_th per direction (dim each), max(|v_bulk|) + 3 max(v_th) over xyz parts,
//  q^2 n / m (its omega_p^2 / c^2), and the lightest species' sum of q^2 n / (m v_th^2) per
//  direction; then the totals: max |sum q n|, max sum |q| n, max sum q^2 n / m, max |B|
template<std::size_t dim>
struct SetupMaxima
{
    static constexpr std::size_t per_pop = 2 * dim + 3;
    std::vector<double> values; // per_pop per population, then dim (Debye), then 4

    explicit SetupMaxima(std::size_t const n_pops)
        : values(per_pop * n_pops + dim + 4, 0.)
    {
    }
    double& pop(std::size_t const p, std::size_t const i) { return values[per_pop * p + i]; }
    double& debye(std::size_t const n_pops, std::size_t const d)
    {
        return values[per_pop * n_pops + d];
    }
    double& total(std::size_t const n_pops, std::size_t const i)
    {
        return values[per_pop * n_pops + dim + i];
    }
};

void warn_setup(std::vector<std::string> const& problems);

inline void warn_setup(std::vector<std::string> const& problems)
{
    if (damn::comm::rank() != 0)
        return;
    for (auto const& problem : problems)
        std::cerr << "plamn fully kinetic: warning: " << problem << '\n';
}

} // namespace plamn::solver::fully_kinetic::detail


namespace plamn::solver::fully_kinetic
{
template<auto opts>
void check_setup(FKLevel<opts> level, input::Simulation const& sim, double const dt,
                 SetupLimits const& limits)
{
    auto constexpr dim = opts.dimension;
    using Maxima       = detail::SetupMaxima<dim>;
    using Centering    = damn::core::Centering;
    auto const& pops   = sim.ions;
    auto const n_pops  = pops.size();
    auto const c       = sim.fully_kinetic->c_over_va;
    auto const& boxes  = level.hierarchy.boxes;
    auto const& dl     = boxes.dx;

    double lightest = pops.at(0).mass;
    for (auto const& pop : pops)
        lightest = std::min(lightest, pop.mass);

    std::size_t n_cells = 1;
    for (std::size_t d = 0; d < dim; ++d)
        n_cells *= static_cast<std::size_t>(boxes.domain.upper[d] - boxes.domain.lower[d] + 1);

    Maxima maxima{n_pops};
    level.per_patch([&](auto& patch) {
        auto const& layout = patch.layout;
        auto const cells   = damn::core::coordinate_vectors(
            layout.dx, layout.cells, mkn::kul::ConstArray<Centering, dim>(Centering::dual));
        auto const xyz = cells.spans();
        auto const n   = cells.size();
        auto const at  = [&](input::Profile const& profile) { return profile.function(xyz); };

        std::array<std::vector<double>, 4> totals; // sum q n, sum |q| n, sum q^2 n / m, |B|^2
        for (auto& t : totals)
            t.assign(n, 0.);
        std::array<std::vector<double>, dim> inverse_debye2;
        for (auto& v : inverse_debye2)
            v.assign(n, 0.);
        for (auto const& b : sim.electromag.magnetic)
        {
            auto const B = at(b);
            for (std::size_t i = 0; i < n; ++i)
                totals[3][i] += (*B)[i] * (*B)[i];
        }

        for (std::size_t p = 0; p < n_pops; ++p)
        {
            auto const& pop = pops[p];
            auto const tail
                = std::sqrt(2 * std::log(static_cast<double>(n_cells) * pop.nbr_part_per_cell)) + 1;
            auto const dens  = at(pop.density);
            auto const bulk  = std::array{at(pop.bulk_velocity[0]), at(pop.bulk_velocity[1]),
                                          at(pop.bulk_velocity[2])};
            auto const therm = std::array{at(pop.thermal_velocity[0]), at(pop.thermal_velocity[1]),
                                          at(pop.thermal_velocity[2])};
            bool const magnetic = pop.basis == core::Basis::Magnetic;
            std::array<std::optional<decltype(at(pop.magnetic[0]))>, 3> along;
            if (magnetic)
                for (std::size_t k = 0; k < 3; ++k)
                    along[k].emplace(at(pop.magnetic[k]));
            for (std::size_t i = 0; i < n; ++i)
            {
                // the loader's: no particle where the density is under the cutoff, nothing to
                //  bound there
                auto const nd = (*dens)[i] + pop.density_background;
                if (nd < pop.density_cut_off)
                    continue;
                // the velocities as drawn: in the magnetic basis, rotated to the axes (the
                //  thermal spread per axis: independent normals along the basis' vectors)
                std::array<double, 3> bulk_v{(*bulk[0])[i], (*bulk[1])[i], (*bulk[2])[i]};
                std::array<double, 3> therm_v{(*therm[0])[i], (*therm[1])[i], (*therm[2])[i]};
                if (magnetic)
                {
                    std::array<std::array<double, 3>, 3> basis;
                    core::localMagneticBasis({(**along[0])[i], (**along[1])[i], (**along[2])[i]},
                                             basis);
                    bulk_v = core::basisTransform(basis, bulk_v);
                    std::array<double, 3> spread{};
                    for (std::size_t j = 0; j < 3; ++j)
                        for (std::size_t k = 0; k < 3; ++k)
                            spread[j] += basis[k][j] * basis[k][j] * therm_v[k] * therm_v[k];
                    for (std::size_t j = 0; j < 3; ++j)
                        therm_v[j] = std::sqrt(spread[j]);
                }
                totals[0][i] += pop.charge * nd;
                totals[1][i] += std::abs(pop.charge) * nd;
                auto const wp2 = pop.charge * pop.charge * nd / pop.mass;
                totals[2][i] += wp2;
                maxima.pop(p, 2 * dim + 2) = std::max(maxima.pop(p, 2 * dim + 2), wp2);
                double v = 0, vth = 0;
                for (std::size_t k = 0; k < 3; ++k)
                {
                    v   = std::max(v, std::abs(bulk_v[k]));
                    vth = std::max(vth, therm_v[k]);
                }
                maxima.pop(p, 2 * dim)     = std::max(maxima.pop(p, 2 * dim), v);
                maxima.pop(p, 2 * dim + 1) = std::max(maxima.pop(p, 2 * dim + 1), vth);
                for (std::size_t d = 0; d < dim; ++d)
                {
                    auto const vb    = std::abs(bulk_v[d]);
                    maxima.pop(p, d) = std::max(maxima.pop(p, d), vb);
                    maxima.pop(p, dim + d)
                        = std::max(maxima.pop(p, dim + d), vb + tail * therm_v[d]);
                    if (pop.mass == lightest)
                        inverse_debye2[d][i] += wp2 / (therm_v[d] * therm_v[d]);
                }
            }
        }
        for (std::size_t d = 0; d < dim; ++d)
            for (auto const v : inverse_debye2[d])
                maxima.debye(n_pops, d) = std::max(maxima.debye(n_pops, d), v);
        for (std::size_t i = 0; i < n; ++i)
        {
            maxima.total(n_pops, 0) = std::max(maxima.total(n_pops, 0), std::abs(totals[0][i]));
            maxima.total(n_pops, 1) = std::max(maxima.total(n_pops, 1), totals[1][i]);
            maxima.total(n_pops, 2) = std::max(maxima.total(n_pops, 2), totals[2][i]);
            maxima.total(n_pops, 3) = std::max(maxima.total(n_pops, 3), totals[3][i]);
        }
    });
    damn::comm::all_reduce(std::span{maxima.values}, damn::comm::Op::max);

    // E^0 is 0: the Gauss residual div E - c^2 rho stays at -c^2 rho(0), a charge present at
    //  the start a frozen background the fields never see
    auto const separation = maxima.total(n_pops, 0) / maxima.total(n_pops, 1);
    if (separation > limits.net_charge)
        throw std::runtime_error(std::format(
            "plamn fully kinetic: a relative charge density {:.3g} at the start, E^0 = 0: it "
            "would act as a frozen background",
            separation));

    // Yee and leapfrog in a cold plasma: sin^2(w dt/2) = (w_p dt/2)^2 + c^2 dt^2 sum k^2
    double inverse_dx2 = 0;
    for (std::size_t d = 0; d < dim; ++d)
        inverse_dx2 += 1. / (dl[d] * dl[d]);
    auto const w_p       = c * std::sqrt(maxima.total(n_pops, 2));
    auto const stability = (w_p * dt / 2) * (w_p * dt / 2) + c * c * dt * dt * inverse_dx2;
    if (stability >= 1)
        throw std::runtime_error(std::format(
            "plamn fully kinetic: (w_p dt / 2)^2 + c^2 dt^2 sum 1/dx^2 = {:.3f} >= 1, the "
            "leapfrog is unstable",
            stability));

    std::vector<std::string> problems;
    if (w_p * dt > limits.accurate_plasma_dt)
        problems.push_back(std::format("the total plasma frequency times dt: {:.3f}", w_p * dt));
    auto const B = std::sqrt(maxima.total(n_pops, 3));
    for (std::size_t p = 0; p < n_pops; ++p)
    {
        auto const& pop      = pops[p];
        auto const cyclotron = std::abs(pop.charge) * B / pop.mass;
        if (cyclotron * dt > limits.accurate_cyclotron_dt)
            problems.push_back(
                std::format("{}'s cyclotron frequency times dt: {:.3f}", pop.name, cyclotron * dt));
        for (std::size_t d = 0; d < dim; ++d)
        {
            // a particle crossing a cell in a step stops the run (the deposit's check)
            if (maxima.pop(p, d) * dt >= dl[d])
                throw std::runtime_error(std::format(
                    "plamn fully kinetic: {}'s bulk velocity times dt along {}: {:.3g} >= dx",
                    pop.name, "xyz"[d], maxima.pop(p, d) * dt));
            if (maxima.pop(p, dim + d) * dt >= dl[d])
                problems.push_back(std::format(
                    "{}'s thermal tail along {} (|v_bulk| + sqrt(2 ln N) + 1 v_th) dt: {:.3g} >= "
                    "dx, its tail particles will stop the run",
                    pop.name, "xyz"[d], maxima.pop(p, dim + d) * dt));
        }
        auto const speed = maxima.pop(p, 2 * dim) + 3 * maxima.pop(p, 2 * dim + 1);
        if (speed / c > limits.speed_over_light)
            problems.push_back(
                std::format("{}'s (|v_bulk| + 3 v_th) / c: {:.2f}, the pusher is not relativistic",
                            pop.name, speed / c));
    }
    // finite grid heating, driven by the lightest species
    for (std::size_t d = 0; d < dim; ++d)
        if (auto const inverse2 = maxima.debye(n_pops, d); inverse2 > 0)
        {
            auto const debye = 1. / (c * std::sqrt(inverse2));
            if (dl[d] > limits.dx_over_debye * debye)
                problems.push_back(std::format(
                    "the lightest species' Debye length along {}: dx / lambda_D = {:.1f}, expect "
                    "numerical heating",
                    "xyz"[d], dl[d] / debye));
        }
    detail::warn_setup(problems);
}

} // namespace plamn::solver::fully_kinetic

#endif // PLAMN_SOLVER_FULLY_KINETIC_SETUP_CHECKS_HPP
