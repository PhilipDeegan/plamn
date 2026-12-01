#ifndef PLAMN_SOLVER_STACKS_HPP
#define PLAMN_SOLVER_STACKS_HPP

// the types of each model a build enables: empty when the model
//  is not, so a build never names a disabled model's types

#include "plamn/models/hybrid/patch.hpp"
#include "plamn/models/hybrid/resources.hpp" // IWYU pragma: keep (ADL: for_each_resource)

#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/mhd/model.hpp"
#include "plamn/solver/model_def.hpp"

namespace plamn::solver
{
template<auto opts, bool enabled = has_hybrid_v<opts>>
struct HybridStack
{
};

template<auto opts>
struct HybridStack<opts, true>
{
    using Patch_t     = models::HybridPatch<opts>;
    using Model_t     = HybridModel<opts>;
    using LevelData_t = Model_t::LevelData_t;
    using Splitter_t  = Model_t::Splitter_t;
};

template<auto opts, bool enabled = has_mhd_v<opts>>
struct MHDStack
{
};

template<auto opts>
struct MHDStack<opts, true>
{
    using Model_t          = MHDModel<opts>;
    using Patch_t          = Model_t::Patch_t;
    using LevelData_t      = Model_t::LevelData_t;
    using Reconstruction_t = Model_t::Reconstruction;
};

} // namespace plamn::solver

#endif // PLAMN_SOLVER_STACKS_HPP
