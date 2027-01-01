#ifndef PLAMN_SOLVER_MODELS_HPP
#define PLAMN_SOLVER_MODELS_HPP

// the models of a simulation and which levels each owns: levels [0, mhd_levels) MHD, the rest
//  hybrid (the input's simulation/AMR/max_mhd_level); the fully kinetic model alone in its build,
//  every level its. With one model enabled, every level is that model's and visit is a direct
//  call, without a run time test

#include "plamn/core/data/grid/ghost_width_calculator.hpp"

#include "plamn/solver/fully_kinetic/model.hpp"
#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/mhd/model.hpp"
#include "plamn/solver/model_def.hpp"

#include "plamn/input/models.hpp"
#include "plamn/input/simulation.hpp"

#include "damn/core/def.hpp"

#include <cstddef>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <vector>

namespace plamn::solver
{
template<typename Model>
inline constexpr bool is_mhd_model_v = false;

template<auto opts>
inline constexpr bool is_mhd_model_v<MHDModel<opts, true>> = true;

template<typename Model>
inline constexpr bool is_hybrid_model_v = false;

template<auto opts>
inline constexpr bool is_hybrid_model_v<HybridModel<opts, true>> = true;

template<typename Model>
inline constexpr bool is_fk_model_v = false;

template<auto opts>
inline constexpr bool is_fk_model_v<FKModel<opts, true>> = true;

template<auto opts>
struct Models
{
    static constexpr bool hybrid_on = has_hybrid_v<opts>;
    static constexpr bool mhd_on    = has_mhd_v<opts>;
    static constexpr bool fk_on     = has_fk_v<opts>;
    static_assert(hybrid_on or mhd_on or fk_on, "plamn: a simulation needs a model");
    static_assert(!fk_on or !(hybrid_on or mhd_on), "plamn: the fully kinetic model alone");

    // the field ghost width of the build's patches: the hybrid model's if enabled, else its model's
    static constexpr int field_ghost_width = []() {
        if constexpr (hybrid_on)
            return static_cast<int>(HybridModel<opts>::Patch_t::field_ghost_width);
        else if constexpr (fk_on)
            return static_cast<int>(FKModel<opts>::Patch_t::field_ghost_width);
        else
            return static_cast<int>(MHDModel<opts>::Patch_t::field_ghost_width);
    }();

    HybridModel<opts> hybrid{};
    MHDModel<opts> mhd{};
    FKModel<opts> fk{};
    int mhd_levels = 0; // levels below it are MHD
    int max_levels = 1; // the input's AMR/max_nbr_levels

    // whether some level is the model's: a build with both models runs either alone too (its
    //  model's setup, input and resources only when it has levels)
    MKN_KUL_FN_SIG_RET bool has_mhd_levels() const { return mhd_on and mhd_levels > 0; }
    MKN_KUL_FN_SIG_RET bool has_hybrid_levels() const
    {
        return hybrid_on and mhd_levels < max_levels;
    }
    MKN_KUL_FN_SIG_RET bool has_fk_levels() const { return fk_on; }

    MKN_KUL_FN_SIG_RET bool is_mhd(std::size_t const ln) const
    {
        if constexpr (!mhd_on)
            return false;
        else if constexpr (!hybrid_on)
            return true;
        else
            return static_cast<int>(ln) < mhd_levels;
    }

    // fn(the model owning level ln)
    decltype(auto) visit(std::size_t const ln, auto&& fn)
    {
        if constexpr (fk_on)
            return fn(fk);
        else if constexpr (!mhd_on)
            return fn(hybrid);
        else if constexpr (!hybrid_on)
            return fn(mhd);
        else
            return is_mhd(ln) ? fn(mhd) : fn(hybrid);
    }

    // fn(model) for every enabled model
    void for_each(auto&& fn)
    {
        if constexpr (mhd_on)
            fn(mhd);
        if constexpr (hybrid_on)
            fn(hybrid);
        if constexpr (fk_on)
            fn(fk);
    }

    // the levels from n on gone
    void truncate(std::size_t const n)
    {
        for_each([&](auto& model) { model.truncate(n); });
    }

    // the levels each model owns (max_levels: the AMR's max_nbr_levels): input::mhd_levels, its
    //  models (none: the build's), each enabled by the build
    void set_levels(input::Simulation const& sim, int const max_levels_)
    {
        max_levels     = max_levels_;
        auto const has = [&](input::Model const m) {
            return std::ranges::find(sim.models, m) != sim.models.end();
        };
        // none named: the build's
        bool const fk_named_wrong
            = has(input::Model::fully_kinetic) ? !fk_on : fk_on and !sim.models.empty();
        if ((has(input::Model::hybrid) and !hybrid_on) or (has(input::Model::mhd) and !mhd_on)
            or fk_named_wrong)
            throw std::runtime_error("plamn: the build does not enable the models of the input");
        if constexpr (fk_on)
        {
            if (max_levels != 1)
                throw std::runtime_error("plamn: the fully kinetic model on one level ("
                                         + std::to_string(max_levels)
                                         + " max_nbr_levels): refinement to come");
            if (sim.max_mhd_level.value_or(0) != 0)
                throw std::runtime_error("plamn: max_mhd_level "
                                         + std::to_string(*sim.max_mhd_level)
                                         + " with the fully kinetic model: no MHD level");
            return;
        }
        mhd_levels = input::mhd_levels(sim.models, sim.max_mhd_level, max_levels, !hybrid_on);
        if (!mhd_on and mhd_levels > 0)
            throw std::runtime_error("plamn: MHD levels (max_mhd_level "
                                     + std::to_string(mhd_levels)
                                     + ") in a build without the MHD model");
        if (!hybrid_on and mhd_levels < max_levels)
            throw std::runtime_error("plamn: hybrid levels (max_mhd_level "
                                     + std::to_string(mhd_levels) + " < max_nbr_levels "
                                     + std::to_string(max_levels)
                                     + ") in a build without the hybrid model");
        if constexpr (hybrid_on and mhd_on)
        {
            // over an MHD level nothing refines the moments onto the level ghosts: the level
            //  ghost particles, spawned over the particle ghost width, must complete them
            auto constexpr spawned = core::particleGhostWidth<opts.interp_order>();
            auto constexpr needed  = core::ohmLevelGhostParticleWidth<opts.interp_order>();
            if (spawned < needed and mhd_levels > 0 and mhd_levels < max_levels)
                throw std::runtime_error(
                    "plamn coupling: a hybrid level over an MHD level needs level ghost particles "
                    "over "
                    + std::to_string(needed) + " cells (interpolation order "
                    + std::to_string(opts.interp_order) + "), the particle ghost width is "
                    + std::to_string(spawned)
                    + ": they do not complete the ion moments on the node beyond the level, "
                      "which Ohm reads (plamn#378)");
        }
    }
};

} // namespace plamn::solver

#endif // PLAMN_SOLVER_MODELS_HPP
