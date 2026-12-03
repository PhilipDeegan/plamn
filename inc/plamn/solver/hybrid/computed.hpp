#ifndef PLAMN_SOLVER_HYBRID_COMPUTED_HPP
#define PLAMN_SOLVER_HYBRID_COMPUTED_HPP

// the hybrid model's computed quantities: the momentum tensor of all populations deposited into
//  one, and of each. Computed on a level by solver/hybrid/compute.hpp

#include "plamn/core/models/quantities/hybrid_quantities.hpp"
#include "plamn/core/numerics/moments/momentum_tensor.hpp"

#include "plamn/solver/hybrid/model.hpp"

#include <array>
#include <cstddef>
#include <format>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace plamn::solver::hybrid
{
// resource(key, names): the grids a border sum adds up, every patch's deposit completed by it
template<auto opts>
void setup_computed(HybridModel<opts>& model, auto&& resource)
{
    using Patch_t = HybridModel<opts>::Patch_t;
    using Grid_t  = Patch_t::Grid_t;
    using Qty     = core::HybridQuantity::Scalar;
    std::array<char const*, 6> constexpr ijk{"_xx", "_xy", "_xz", "_yy", "_yz", "_zz"};
    auto const qtys = core::HybridQuantity::componentsQuantities(core::HybridQuantity::Tensor::M);

    // tensor_of(patch): the tensor view deposited through, its components named as the grids
    //  (Field::setBuffer checks); pops_of(patch): the populations deposited
    auto const add_tensor = [&](std::string const& key, std::string const& name, auto tensor_of,
                                auto pops_of) {
        std::vector<std::pair<std::string, Qty>> grids;
        std::vector<std::string> names;
        for (std::size_t c = 0; c < ijk.size(); ++c)
        {
            grids.emplace_back(name + ijk[c], qtys[c]);
            names.push_back(grids.back().first);
        }
        resource(key, names);
        auto const deposit = [=](Patch_t& patch, std::vector<Grid_t*> const& g) {
            auto& tensor = tensor_of(patch);
            for (std::size_t c = 0; c < g.size(); ++c)
            {
                tensor[c].setBuffer(g[c]);
                g[c]->fill(0.);
            }
            core::deposit_momentum_tensor<opts.interp_order>(tensor, pops_of(patch), patch.layout);
        };
        model.computed[key] = {grids, deposit, key};
    };

    add_tensor(
        "/ions/momentum_tensor", "momentumTensor",
        [](Patch_t& patch) -> auto& { return patch.ions.momentumTensor(); },
        [](Patch_t& patch) -> auto& { return patch.ions; });
    for (std::size_t i = 0; i < model.population_names.size(); ++i)
        add_tensor(
            "/ions/pop/" + model.population_names[i] + "/momentum_tensor",
            model.population_names[i] + "_momentumTensor",
            [i](Patch_t& patch) -> auto& { return patch.ions.population(i).momentumTensor(); },
            [i](Patch_t& patch) { return std::span{&patch.ions.population(i), 1}; });
}

} // namespace plamn::solver::hybrid

#endif // PLAMN_SOLVER_HYBRID_COMPUTED_HPP
