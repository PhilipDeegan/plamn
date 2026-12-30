#ifndef PLAMN_LOAD_BALANCER_RECORD_HPP
#define PLAMN_LOAD_BALANCER_RECORD_HPP

// a line of the decomposition log, damn's (damn::mpi::record) with each level's model's weights
//  and plamn's keys: doc/load_balancer/decomposition_log.md
// collective: the weights are summed over the ranks, so every rank calls it at the same points

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy
// IWYU pragma: no_forward_declare plamn::load_balancer::LoadBalancer

#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/mhd/model.hpp"
#include "plamn/solver/models.hpp"

#include "plamn/load_balancer/load_balancer.hpp"
#include "plamn/load_balancer/weights.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/core/geometry/box.hpp" // IWYU pragma: keep (Box)
#include "damn/mpi/decomposition_log.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cstddef>
#include <ostream>
#include <type_traits>
#include <vector>

namespace plamn::load_balancer
{
// a line if the log is on (and, unless at.always, the decomposition changed): a hybrid level's
//  weights its particles (particle_weights), an MHD level's its cells
template<auto opts>
void record(LoadBalancer<opts.dimension>& lb, damn::amr::cartesian::Hierarchy<opts.dimension>& h,
            solver::Models<opts>& models, damn::mpi::LogEvent const& at);
} // namespace plamn::load_balancer

namespace plamn::load_balancer::detail
{
// the cells about a patch its work reads: the field ghost width
template<auto opts>
MKN_KUL_FN_SIG_RET constexpr int reach();
// the particle push timed per patch (a per patch mover)
template<auto opts>
MKN_KUL_FN_SIG_RET constexpr bool busy_push();
} // namespace plamn::load_balancer::detail

namespace plamn::load_balancer
{

template<auto opts>
void record(LoadBalancer<opts.dimension>& lb, damn::amr::cartesian::Hierarchy<opts.dimension>& h,
            solver::Models<opts>& models, damn::mpi::LogEvent const& at)
{
    auto const weights_of = [&](std::size_t const ln, auto const& boxes) {
        std::vector<double> w;
        for (auto const& b : boxes)
            w.push_back(static_cast<double>(b.size()));
        models.visit(ln, [&](auto& model) {
            if constexpr (solver::is_hybrid_model_v<std::remove_cvref_t<decltype(model)>>)
                w = particle_weights(lb, h, models, static_cast<int>(ln), boxes);
        });
        return w;
    };
    damn::mpi::record(lb.log, h, at, detail::reach<opts>(), weights_of, [](std::ostream& os) {
        os << R"(,"interp":)" << opts.interp_order << R"(,"busy_push":)"
           << detail::busy_push<opts>();
    });
}

} // namespace plamn::load_balancer

namespace plamn::load_balancer::detail
{

template<auto opts>
constexpr int reach()
{
    if constexpr (solver::Models<opts>::hybrid_on)
        return solver::HybridModel<opts>::Patch_t::field_ghost_width;
    else
        return solver::MHDModel<opts>::Patch_t::field_ghost_width;
}

template<auto opts>
constexpr bool busy_push()
{
    if constexpr (solver::Models<opts>::hybrid_on)
        return solver::HybridModel<opts>::Patch_t::per_patch_mover;
    else
        return false;
}

} // namespace plamn::load_balancer::detail

#endif // PLAMN_LOAD_BALANCER_RECORD_HPP
