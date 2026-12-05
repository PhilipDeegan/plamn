#ifndef PLAMN_CORE_NUMERICS_AMPERE_AMPERE_TRANSFORMER_HPP
#define PLAMN_CORE_NUMERICS_AMPERE_AMPERE_TRANSFORMER_HPP

#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/numerics/ampere/ampere.hpp"
#include "plamn/core/numerics/differential_operators.hpp"
#include "plamn/core/numerics/field_transform.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"

#include "mkn/kul/for.hpp"
#include "mkn/kul/std/array.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace plamn::core
{

// what one region (a patch, a tile) needs: plain views, device copyable
template<typename Curl_t, typename VecField_t, typename Box_t>
struct AmpereTile
{
    Curl_t curl;
    VecField_t J;
    std::array<Box_t, 3> boxes;
};


// J = curl(B), Ampere per point on the box `box` selects per J component; where and how it runs:
//  field_transform.hpp. J ghosts between tiles are not synced (sync_inner_ghosts)
template<AmpereBox box = AmpereBox{}>
class AmpereTransformer
{
public:
    template<typename Layout>
    static auto box_for(Layout const& layout, auto const& Jc)
    {
        if constexpr (box.mode == AmpereMode::ShrinkedGhost)
            return damn::core::shrink(ghost_box(layout, Jc), amount<Layout>());
        else
            return damn::core::grow(domain_box(layout, Jc), amount<Layout>());
    }

    template<typename Layout, typename VecField>
    void operator()(Layout const& layout, VecField const& B, VecField& J) const
    {
        field_transform::on_patch(*this, layout, B, J);
    }
    void on_tile(std::size_t const ti, auto const& B, auto& J) const
    {
        field_transform::on_tile(*this, ti, B, J);
    }

    template<typename Layout, typename B_t, typename J_t>
    static auto item(Layout const& layout, B_t const& B, J_t const& J)
    {
        auto const boxes
            = mkn::kul::for_N_make_array<3>([&](auto c) { return box_for(layout, J[c]); });
        auto const curlB = curl(layout, B);
        using Box_t      = std::decay_t<decltype(boxes)>::value_type;
        return AmpereTile<std::decay_t<decltype(curlB)>, J_t, Box_t>{curlB, J, boxes};
    }

    static void kernel(auto&& run)
    {
        run([] DAMN_ALL(auto& it, auto const c, auto const& ijk) {
            if (c == 0)
                Ampere{}(ijk, it.J[0], it.curl.x);
            else if (c == 1)
                Ampere{}(ijk, it.J[1], it.curl.y);
            else
                Ampere{}(ijk, it.J[2], it.curl.z);
        });
    }

private:
    template<typename Layout>
    static auto amount()
    {
        auto constexpr dim = Layout::dimension;
        return damn::core::Point<std::uint32_t, dim>{
            mkn::kul::ConstArray<std::uint32_t, dim>(box.amount)};
    }
};

// the hybrid model's: J on the physical box + 1, what Ohm and the electrons read, so J is never
//  exchanged (MHD's: the default, the ghost box - 1)
using HybridAmpereTransformer = AmpereTransformer<AmpereBox{AmpereMode::GrownPhysical, 1}>;

} // namespace plamn::core

#endif /* PLAMN_CORE_NUMERICS_AMPERE_AMPERE_TRANSFORMER_HPP */
