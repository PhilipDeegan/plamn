#ifndef PLAMN_SOLVER_HYBRID_MOMENTS_HPP
#define PLAMN_SOLVER_HYBRID_MOMENTS_HPP

// the ions' moments, from the populations' complete (border summed) particle density and flux

#include "plamn/core/data/field/level_fields.hpp"
#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"

#include "mkn/kul/for.hpp"
#include "phlop/timing/scope.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <tuple>

namespace plamn::solver::hybrid
{
// the moments of every Ions visit(fn) calls fn with, their buffers as one set; pops: an Ions to
//  read the populations' charge and mass from (every Ions' the same, populated or not); charge:
//  also the charge density (each population's included) and charge flux. All primal: a
//  population's scalars and vector components are views of the same shapes, a kernel per
//  population on the device, the first assigning, the last dividing by the mass density
template<auto alloc_mode, bool charge = true>
void ion_moments(auto const& pops, auto const& visit)
{
    using T        = double;
    using Fields_t = core::LevelFields<alloc_mode>;
    auto const of  = [&](auto const get) { return core::fields_of<alloc_mode>(visit, get); };
    auto const components
        = [&](auto const get) { return core::components_of<alloc_mode>(visit, get); };

    auto r = of([](auto& ions) -> auto& { return ions.massDensity(); });
    auto v = components([](auto& ions) -> auto& { return ions.velocity(); });
    for (std::size_t k = 0; k < pops.size(); ++k)
    {
        auto const q     = pops.population(k).charge();
        auto const m     = pops.population(k).mass();
        bool const first = k == 0;
        bool const last  = k + 1 == pops.size();
        auto const n
            = of([k](auto& ions) -> auto& { return ions.population(k).particleDensity(); });
        auto const f   = components([k](auto& ions) -> auto& { return ions.population(k).flux(); });
        auto const add = [first] DAMN_ALL(T & sum, T const x) { sum = first ? x : sum + x; };
        auto const mass_op = [=] DAMN_ALL(T & r_, T & vx, T & vy, T & vz, T const n_, T const fx,
                                          T const fy, T const fz, auto&...) {
            add(r_, m * n_);
            add(vx, m * fx);
            add(vy, m * fy);
            add(vz, m * fz);
            if (last)
            {
                vx = vx / r_;
                vy = vy / r_;
                vz = vz / r_;
            }
        };
        auto const views = std::tie(r, v[0], v[1], v[2], n, f[0], f[1], f[2]);
        if constexpr (charge)
        {
            auto c  = of([](auto& ions) -> auto& { return ions.chargeDensity(); });
            auto cs = of([k](auto& ions) -> auto& { return ions.population(k).chargeDensity(); });
            auto j  = components([](auto& ions) -> auto& { return ions.chargeFlux(); });
            auto const charge_op = [=] DAMN_ALL(T&, T&, T&, T&, T const n_, T const fx, T const fy,
                                                T const fz, T& c_, T& cs_, T& jx, T& jy, T& jz) {
                cs_ = q * n_;
                add(c_, cs_);
                add(jx, q * fx);
                add(jy, q * fy);
                add(jz, q * fz);
            };
            Fields_t::for_each_value(std::tuple_cat(views, std::tie(c, cs, j[0], j[1], j[2])),
                                     mass_op, charge_op);
        }
        else
            Fields_t::for_each_value(views, mass_op);
    }
}

// the ion current on the E nodes, Ohm's (deposits_fluxE): sum_s q_s fluxE_s. A component on
//  the moment nodes is not deposited on the E nodes (the moment flux has the gather's weights
//  there): its sum is the populations' flux's
template<auto alloc_mode, std::size_t dim>
void ion_charge_fluxE(auto const& pops, auto const& visit)
{
    using T          = double;
    using Fields_t   = core::LevelFields<alloc_mode>;
    using Scalar     = core::HybridQuantity::Scalar;
    auto const comps = [&](auto const get) { return core::components_of<alloc_mode>(visit, get); };

    auto j = comps([](auto& ions) -> auto& { return ions.chargeFluxE(); });
    for (std::size_t k = 0; k < pops.size(); ++k)
    {
        auto const q     = pops.population(k).charge();
        bool const first = k == 0;
        auto const fE    = comps([k](auto& ions) -> auto& { return ions.population(k).fluxE(); });
        auto const f     = comps([k](auto& ions) -> auto& { return ions.population(k).flux(); });
        auto const add   = [=] DAMN_ALL(T & sum, T const x) { sum = first ? q * x : sum + q * x; };
        mkn::kul::for_N<3>([&](auto c) {
            auto constexpr qty = std::array{Scalar::Ex, Scalar::Ey, Scalar::Ez}[c];
            if constexpr (core::on_moment_nodes<dim, qty>())
                Fields_t::for_each_value(std::tie(j[c], f[c]), add);
            else
                Fields_t::for_each_value(std::tie(j[c], fE[c]), add);
        });
    }
}

namespace detail
{
    // fn(pops, visit) with the level's Ions: on the device the level's buffers as one, on the
    //  host each patch's on damn's pools
    template<auto opts>
    void per_ions(auto& level, auto&& fn)
    {
        if constexpr (opts.alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
        {
            auto const& patches = level.data().data;
            if (patches.empty())
                return;
            fn(patches.front()->ions,
               [&](auto&& f) { level.per_patch([&](auto& patch) { f(patch.ions); }); });
        }
        else
            level.per_patch_threaded(
                [&](auto& patch) { fn(patch.ions, [&](auto&& f) { f(patch.ions); }); });
    }

    template<auto opts, bool charge>
    void ion_moments_level(auto& level)
    {
        per_ions<opts>(level, [](auto const& pops, auto const& visit) {
            ion_moments<opts.alloc_mode, charge>(pops, visit);
            if constexpr (charge and core::deposits_fluxE(opts.layout_mode))
                ion_charge_fluxE<opts.alloc_mode, opts.dimension>(pops, visit);
        });
    }
} // namespace detail

// charge and mass density, bulk velocity, charge flux (and on the E nodes, deposits_fluxE): what
//  the step reads
template<auto opts>
void compute_moments(auto&& level)
{
    DAMN_LOG_SCOPE(1, "Simulator::compute_moments_");
    detail::ion_moments_level<opts, /*charge=*/true>(level);
}

// the mass density and bulk velocity only: the charge density and flux as they are
template<auto opts>
void compute_bulk_velocity(auto&& level)
{
    detail::ion_moments_level<opts, /*charge=*/false>(level);
}

} // namespace plamn::solver::hybrid

#endif // PLAMN_SOLVER_HYBRID_MOMENTS_HPP
