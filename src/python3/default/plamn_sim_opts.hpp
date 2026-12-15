#ifndef PLAMN_SIM_OPTS_HPP
#define PLAMN_SIM_OPTS_HPP

// the simulator a plamn_cpp_<id> module is built for. ./mkn.py writes one per permutation
//  (bin/gen/<module>/plamn_sim_opts.hpp, first on the include path); this default (1D AoSMapped
//  CPU) is for builds without it, e.g. res/ci/compile_db.py's

#include "plamn/simulator/simulator_def.hpp"

#define PLAMN_SIM_MODULE plamn_cpp_1_1_2_AoSMapped_CPU // NB_MODULE's name: a token

namespace plamn::python3
{
auto constexpr sim_opts
    = plamn::SimOpts{.dimension           = 1,
                     .interp_order        = 1,
                     .nbRefinedPart       = 2,
                     .layout_mode         = plamn::core::LayoutMode::AoSMapped,
                     .alloc_mode          = damn::AllocatorMode::CPU,
                     .reconstruction_type = plamn::MHDOpts::ReconstructionType::MHDOff,
                     .slope_limiter_type  = plamn::MHDOpts::SlopeLimiterType::MHDOff,
                     .riemann_solver_type = plamn::MHDOpts::RiemannSolverType::MHDOff};
} // namespace plamn::python3

#endif // PLAMN_SIM_OPTS_HPP
