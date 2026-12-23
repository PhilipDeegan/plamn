#ifndef PLAMN_SOLVER_MHD_MODEL_HPP
#define PLAMN_SOLVER_MHD_MODEL_HPP

// the MHD model of a simulation: its patch data per level number, and what its levels' advance
//  needs that is not the levels' data: doc/solver/mhd/model.md

#include "plamn/core/boundary/boundary.hpp"
#include "plamn/core/models/options/mhd_options_def.hpp"
#include "plamn/core/models/quantities/mhd_quantities.hpp"
#include "plamn/core/numerics/godunov/hll.hpp"
#include "plamn/core/numerics/godunov/hlld.hpp"
#include "plamn/core/numerics/ohm/ohm.hpp"
#include "plamn/core/numerics/reconstructions/constant.hpp"
#include "plamn/core/numerics/reconstructions/linear.hpp"
#include "plamn/core/numerics/reconstructions/mp5.hpp"
#include "plamn/core/numerics/reconstructions/weno3.hpp"
#include "plamn/core/numerics/reconstructions/wenoz.hpp"

#include "plamn/amr/field_access.hpp" // IWYU pragma: keep (a member's type)

#include "plamn/models/mhd/patch.hpp"
#include "plamn/models/mhd/resources.hpp" // IWYU pragma: keep (ADL: for_each_resource)

#include "plamn/diagnostic/quantities.hpp"

#include "plamn/solver/model_def.hpp"

#include "plamn/input/boundaries.hpp"
#include "plamn/input/mhd.hpp"
#include "plamn/input/simulation.hpp"

#include "damn/amr/level_data.hpp"
#include "damn/amr/neighbours.hpp" // IWYU pragma: keep (a member's type)
#include "damn/core/def.hpp"
#include "damn/input/amr.hpp"
#include "damn/input/grid.hpp"

#include <cstddef>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>



namespace plamn::solver
{
namespace mhd
{
    // the reconstruction of the simulation's options
    template<auto opts>
    auto constexpr reconstruction()
    {
        using R = MHDOpts::ReconstructionType;
        using L = MHDOpts::SlopeLimiterType;
        if constexpr (opts.reconstruction_type == R::Constant)
            return core::ConstantReconstruction<>{};
        else if constexpr (opts.reconstruction_type == R::Linear)
        {
            static_assert(opts.slope_limiter_type == L::MinMod
                              or opts.slope_limiter_type == L::VanLeer,
                          "plamn: the linear MHD reconstruction needs a slope limiter");
            if constexpr (opts.slope_limiter_type == L::MinMod)
                return core::LinearReconstruction<core::MinModLimiter>{};
            else
                return core::LinearReconstruction<core::VanLeerLimiter>{};
        }
        else if constexpr (opts.reconstruction_type == R::WENO3)
            return core::WENO3Reconstruction<>{};
        else if constexpr (opts.reconstruction_type == R::WENOZ)
            return core::WENOZReconstruction<>{};
        else
        {
            static_assert(opts.reconstruction_type == R::MP5, "plamn: no MHD reconstruction");
            return core::MP5Reconstruction<>{};
        }
    }

    template<auto opts>
    using Reconstruction_t = decltype(reconstruction<opts>());

    // the Riemann solver of the simulation's options
    template<auto opts>
    auto constexpr riemann()
    {
        using S = MHDOpts::RiemannSolverType;
        static_assert(opts.riemann_solver_type == S::Rusanov or opts.riemann_solver_type == S::HLL
                          or opts.riemann_solver_type == S::HLLD,
                      "plamn: Rusanov, HLL and HLLD are the Riemann solvers");
        if constexpr (opts.riemann_solver_type == S::HLLD)
            return core::HLLDRiemann{};
        else if constexpr (opts.riemann_solver_type == S::HLL)
            return core::HLLRiemann{};
        else
            return core::RusanovRiemann{};
    }

    template<auto opts>
    using Riemann_t = decltype(riemann<opts>());

    // the states (the advanced one and the stages) a scheme uses
    MKN_KUL_FN_SIG_RET inline std::size_t n_states(MHDOpts::TimeIntegratorType const scheme)
    {
        switch (scheme)
        {
            case MHDOpts::TimeIntegratorType::Euler: return 1;
            case MHDOpts::TimeIntegratorType::TVDRK2: return 2;
            case MHDOpts::TimeIntegratorType::TVDRK3: return 3;
            case MHDOpts::TimeIntegratorType::SSPRK4_5: return 5;
            default: throw std::runtime_error("plamn: no MHD time integration scheme");
        }
    }
} // namespace mhd

template<auto opts, bool enabled = has_mhd_v<opts>>
struct MHDModel
{
};

template<auto opts>
struct MHDModel<opts, true>
{
    using Reconstruction = mhd::Reconstruction_t<opts>;
    using Riemann        = mhd::Riemann_t<opts>;
    using Quantity       = core::MHDQuantity;
    using Patch_t        = models::MHDPatch<opts>;
    using LevelData_t    = damn::amr::LevelData<opts.dimension, std::unique_ptr<Patch_t>>;

    std::map<int, LevelData_t> levels; // the levels the model is active on
    // what moves together between patches, by key (the transfers' hierarchy/transfers.hpp)
    std::map<std::string, std::vector<damn::amr::ResourcePair>> resources{};
    // damn's field copies by accessors, per resource key: resolved once
    std::map<std::string, std::vector<amr::FieldAccess<Patch_t::field_ghost_width>>> field_access{};
    std::map<std::string, diagnostic::Accessor<Patch_t>> quantities{}; // diagnostics' fields

    double gamma                        = 5. / 3.;
    MHDOpts::TimeIntegratorType scheme  = MHDOpts::TimeIntegratorType::TVDRK2;
    double resistivity                  = 0.;
    double hyper_resistivity            = 0.;
    core::OhmInfo::HyperMode hyper_mode = core::OhmInfo::HyperMode::constant;
    bool hall                           = false;
    core::BoundaryManager<Quantity> boundaries{};

    MKN_KUL_FN_SIG_RET std::size_t n_states() const { return mhd::n_states(scheme); }

    // the levels from n on gone
    void truncate(std::size_t const n)
    {
        levels.erase(levels.lower_bound(static_cast<int>(n)), levels.end());
    }

    // from the input's mhd (checked: input::check, and its fv_method the build's) and its
    //  boundaries (checked against its grid)
    MKN_KUL_FN_SIG_RET static MHDModel from(input::Simulation const& sim)
    {
        if (!sim.mhd)
            throw std::runtime_error("plamn: the MHD model without an MHD input");
        auto const& mhd = *sim.mhd;
        input::check(mhd);
        auto const build = [](auto const& given, auto const built, char const* what) {
            using E = std::remove_cvref_t<decltype(built)>;
            if (given and *given != built)
                throw std::runtime_error(
                    std::format("plamn: mhd/fv_method/{} {}, this build's is {}", what,
                                mkn::kul::dao::names<E>::of[static_cast<std::size_t>(*given)],
                                mkn::kul::dao::names<E>::of[static_cast<std::size_t>(built)]));
        };
        build(mhd.fv_method.reconstruction, opts.reconstruction_type, "reconstruction");
        build(mhd.fv_method.limiter, opts.slope_limiter_type, "limiter");
        build(mhd.fv_method.riemann, opts.riemann_solver_type, "riemann");
        MHDModel m;
        m.gamma             = mhd.gamma;
        m.scheme            = mhd.time_integrator;
        m.resistivity       = mhd.resistivity;
        m.hyper_resistivity = mhd.hyper_resistivity;
        m.hyper_mode        = mhd.hyper_mode;
        m.hall              = mhd.hall;
        input::check(sim.boundaries, damn::input::resolved(sim.grid));
        m.boundaries = core::BoundaryManager<Quantity>{
            sim.boundaries,
            {Quantity::Scalar::rho, Quantity::Scalar::Etot},
            {Quantity::Vector::rhoV, Quantity::Vector::B, Quantity::Vector::E},
            m.gamma};
        return m;
    }
};

} // namespace plamn::solver

#endif // PLAMN_SOLVER_MHD_MODEL_HPP
