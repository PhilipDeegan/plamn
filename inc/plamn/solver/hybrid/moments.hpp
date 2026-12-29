#ifndef PLAMN_SOLVER_HYBRID_MOMENTS_HPP
#define PLAMN_SOLVER_HYBRID_MOMENTS_HPP

// the ions' moments, from the populations' complete (border summed) particle density and flux

#include "plamn/models/level_transform.hpp"

#include "plamn/solver/hybrid/model.hpp"

#include "damn/core/data/grid/level_fields.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/logger.hpp"

#include "phlop/timing/scope.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <tuple>
#include <utility>

namespace plamn::solver::hybrid
{
// the moments of Ions, of(get) the LevelFields of get(ions)'s values (get: an Ions' view); pops:
//  an Ions to read the populations' charge and mass from; charge: also the charge density (each
//  population's included) and charge flux. All primal: a population's scalars and vector
//  components of the same shapes, a kernel per population on the device, the first assigning,
//  the last dividing by the mass density
template<auto alloc_mode, bool charge = true>
void ion_moments_of(auto const& pops, auto const& of)
{
    using T               = double;
    using Fields_t        = damn::core::LevelFields<alloc_mode>;
    auto const components = [&](auto const get) {
        return [&]<std::size_t... c>(std::index_sequence<c...>) {
            return std::array{of([&](auto& x) -> auto& { return get(x)[c]; })...};
        }(std::make_index_sequence<3>{});
    };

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

// the moments of every Ions visit(fn) calls fn with, their buffers as one set
template<auto alloc_mode, bool charge = true>
void ion_moments(auto const& pops, auto const& visit)
{
    ion_moments_of<alloc_mode, charge>(
        pops, [&](auto const get) { return damn::core::fields_of<alloc_mode>(visit, get); });
}
} // namespace plamn::solver::hybrid


namespace plamn::solver::hybrid::detail
{
// over the level's sets: a set's regions, one buffer a field
template<auto opts, bool charge>
void ion_moments_level(auto& level)
{
    using Patch_t = HybridModel<opts>::Patch_t;
    models::level_transform::per_sets<Patch_t>(level, [](auto& patch, auto const& region) {
        ion_moments_of<opts.alloc_mode, charge>(
            patch.ions, [&](auto const get) { return region(get(patch.ions)); });
    });
}
} // namespace plamn::solver::hybrid::detail


namespace plamn::solver::hybrid
{
// charge and mass density, bulk velocity, charge flux: what the step reads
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
