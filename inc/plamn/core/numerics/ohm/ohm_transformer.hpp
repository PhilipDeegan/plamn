#ifndef PLAMN_CORE_NUMERICS_OHM_OHM_TRANSFORMER_HPP
#define PLAMN_CORE_NUMERICS_OHM_OHM_TRANSFORMER_HPP

#include "plamn/core/numerics/differential_operators.hpp"
#include "plamn/core/numerics/ohm/ohm.hpp"

#include "damn/core/data/grid/component.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/field_transform.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (gpu::Vec_t, gpu::TileLauncher: GPU builds)
#include "damn/core/exec/kernels/region_chunks.hpp" // IWYU pragma: keep (run_gpu: GPU builds)

#include "mkn/kul/constexprifier.hpp"
#include "mkn/kul/for.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <type_traits>

namespace plamn::core
{

// what one region (a patch, a tile) needs: plain views, device copyable
template<typename Ohm_t, typename Grad_t, typename Field_t, typename VecField_t, typename Box_t>
struct OhmTile
{
    Ohm_t ohm; // holds the region's layout
    Grad_t gradPe;
    Field_t n;
    VecField_t F, B, J, E; // F: the ion charge flux
    std::array<Box_t, 3> boxes;
};


// E from Ohm's law, Ohm per point on the domain box of each E component; n the ion charge
//  density, F the total ion charge flux (Ohm forms the electron flux F - J itself); where and how
//  it runs: field_transform.hpp. E ghosts between tiles are not synced (sync_inner_ghosts)
class OhmTransformer
{
public:
    // isothermal_Te: the isothermal closure's Te, its pressure term (Ohm::operator()); none:
    //  -grad(Pe) / n
    explicit OhmTransformer(OhmInfo const& info, std::optional<double> const isothermal_Te = {})
        : info_{info}
        , isothermal_Te_{isothermal_Te}
    {
    }

    static auto box_for(auto const& layout, auto const& Ec) { return domain_box(layout, Ec); }

    template<typename Layout, typename VecField, typename Field>
    void operator()(Layout const& layout, Field const& n, VecField const& F, Field const& Pe,
                    VecField const& B, VecField const& J, VecField& Enew) const
    {
        damn::core::field_transform::on_patch(*this, layout, n, F, Pe, B, J, Enew);
    }
    void on_tile(std::size_t const ti, auto const& n, auto const& F, auto const& Pe, auto const& B,
                 auto const& J, auto& Enew) const
    {
        damn::core::field_transform::on_tile(*this, ti, n, F, Pe, B, J, Enew);
    }

    template<typename Layout, typename N_t, typename V_t, typename E_t>
    auto item(Layout const& layout, N_t const& n, V_t const& F, N_t const& Pe, V_t const& B,
              V_t const& J, E_t const& E) const
    {
        auto const boxes
            = mkn::kul::for_N_make_array<3>([&](auto c) { return box_for(layout, E[c]); });
        auto const gradPe = grad(layout, Pe);
        using Box_t       = std::decay_t<decltype(boxes)>::value_type;
        using Item_t      = OhmTile<Ohm<Layout>, std::decay_t<decltype(gradPe)>, N_t, E_t, Box_t>;
        return Item_t{
            Ohm<Layout>{info_, layout, isothermal_Te_.value_or(0)}, gradPe, n, F, B, J, E, boxes};
    }

    // the runtime flags as compile time tags around the point operation
    void kernel(auto&& run) const
    {
        mkn::kul::Constexprifier{info_.isResistive(), info_.isHyperResistive(), info_.hyper_mode,
                                 isothermal_Te_.has_value()}(
            [&]<bool isResistive, bool isHyperResistive, OhmInfo::HyperMode hyper,
                bool isothermal>() {
                run([] DAMN_ALL(auto& it, auto const c, auto const& ijk) {
                    auto const apply = [&]<auto comp>(auto const& gradPe_c) {
                        it.ohm.template
                        operator()<comp, isResistive, isHyperResistive, hyper, isothermal>(
                            ijk, it.n, it.F, gradPe_c, it.B, it.J, it.E);
                    };
                    if (c == 0)
                        apply.template operator()<damn::core::Component::X>(it.gradPe.x);
                    else if (c == 1)
                        apply.template operator()<damn::core::Component::Y>(it.gradPe.y);
                    else
                        apply.template operator()<damn::core::Component::Z>(it.gradPe.z);
                });
            });
    }

private:
    OhmInfo info_;
    std::optional<double> isothermal_Te_;
};

} // namespace plamn::core

#endif /* PLAMN_CORE_NUMERICS_OHM_OHM_TRANSFORMER_HPP */
