#ifndef PLAMN_SOLVER_HYBRID_COMPUTE_HPP
#define PLAMN_SOLVER_HYBRID_COMPUTE_HPP

// a computed quantity (solver/hybrid/computed.hpp) of a level: every patch's local step, then the
//  border sum completing the ghosts' and borders' values

#include "plamn/solver/hybrid/model.hpp"

#include "damn/amr/copy_dao.hpp"
#include "damn/core/logger.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "phlop/timing/scope.hpp"

#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace plamn::solver::hybrid
{
template<auto opts>
MKN_KUL_FN_SIG_RET auto const& computed_of(HybridModel<opts> const& model, std::string const& key)
{
    auto const it = model.computed.find(key);
    if (it == model.computed.end())
        throw std::runtime_error("plamn: no computed quantity " + key);
    return it->second;
}

// key's scratch grids on patch, made on first use
template<auto opts>
MKN_KUL_FN_SIG_RET auto computed_grids(HybridModel<opts> const& model, auto& patch,
                                       std::string const& key)
{
    using Grid_t = HybridModel<opts>::Grid_t;
    std::vector<Grid_t*> out;
    for (auto const& [name, qty] : computed_of(model, key).grids)
        out.push_back(std::addressof(patch.scratch_grid(name, qty))); // Grid overloads operator&
    return out;
}

// collective if key sums borders. First asked for: its grids on every patch of every level, the
//  same resources on every patch (solver/hybrid/patches.hpp)
template<auto opts>
void compute_with(HybridModel<opts>& model, auto&& level, std::string const& key, auto&& local);

template<auto opts>
void compute(HybridModel<opts>& model, auto&& level, std::string const& key)
{
    auto const& c = computed_of(model, key);
    compute_with(model, level, key, c.local);
}

// compute's, each patch's local step local(patch, grids) instead of key's own (key's grids)
template<auto opts>
void compute_with(HybridModel<opts>& model, auto&& level, std::string const& key, auto&& local)
{
    DAMN_LOG_SCOPE(1, "solver::hybrid::compute");
    auto const& c = computed_of(model, key);
    if (model.requested.insert(key).second)
        for (auto& [l, data] : model.levels)
            for (auto& patch : data.data)
                std::ignore = computed_grids(model, *patch, key);
    level.per_patch_threaded([&](auto& patch) { local(patch, computed_grids(model, patch, key)); },
                             key);
    if (!c.border_sum.empty())
        level.copy(damn::amr::sum_borders, c.border_sum);
}

} // namespace plamn::solver::hybrid

#endif // PLAMN_SOLVER_HYBRID_COMPUTE_HPP
