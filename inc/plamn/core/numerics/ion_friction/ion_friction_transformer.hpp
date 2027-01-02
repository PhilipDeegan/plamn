#ifndef PLAMN_CORE_NUMERICS_ION_FRICTION_ION_FRICTION_TRANSFORMER_HPP
#define PLAMN_CORE_NUMERICS_ION_FRICTION_ION_FRICTION_TRANSFORMER_HPP

// the E the ions are pushed with under resistivity: Ohm's E less the friction the ions exert on
//  the electrons, E - eta J, J = curl(B) (the reaction of the friction, not +eta J):
//  doc/core/numerics/ion_friction.md

#include "plamn/core/numerics/differential_operators.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/field_transform.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (gpu::Vec_t, gpu::TileLauncher: GPU builds)
#include "damn/core/exec/kernels/region_chunks.hpp" // IWYU pragma: keep (run_gpu: GPU builds)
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
struct IonFrictionTile
{
    Curl_t curl;
    VecField_t E, Eions;
    std::array<Box_t, 3> boxes, inner; // each component's ghost box, and less its outer layer
};


// Eions = E - eta curl(B) on each Eions component's ghost box; where and how it runs:
//  field_transform.hpp. curl(B) is not known on the ghost box's outer layer (B's neighbours past
//  it): there it is the next layer in's. A tile's on its own ghost box, from its B ghosts: its
//  outer layer where the patch goes on past it is then not the patch's value, and no particle of
//  the tile reads it (they are in its cells, the stencil reaches under the ghost width)
class IonFrictionTransformer
{
public:
    IonFrictionTransformer() = default;
    explicit IonFrictionTransformer(double const eta)
        : eta_{eta}
    {
    }

    template<typename Layout, typename VecField>
    void operator()(Layout const& layout, VecField const& E, VecField const& B,
                    VecField& Eions) const
    {
        damn::core::field_transform::on_patch(*this, layout, E, B, Eions);
    }
    void on_tile(std::size_t const ti, auto const& E, auto const& B, auto& Eions) const
    {
        damn::core::field_transform::on_tile(*this, ti, E, B, Eions);
    }

    template<typename Layout, typename E_t, typename B_t, typename Eions_t>
    static auto item(Layout const& layout, E_t const& E, B_t const& B, Eions_t const& Eions)
    {
        auto constexpr dim = Layout::dimension;
        auto const one
            = damn::core::Point<std::uint32_t, dim>{mkn::kul::ConstArray<std::uint32_t, dim>(1)};
        auto const boxes
            = mkn::kul::for_N_make_array<3>([&](auto c) { return ghost_box(layout, Eions[c]); });
        auto const inner = mkn::kul::for_N_make_array<3>(
            [&](auto c) { return damn::core::shrink(boxes[c], one); });
        auto const curlB = curl(layout, B);
        using Box_t      = std::decay_t<decltype(boxes)>::value_type;
        return IonFrictionTile<std::decay_t<decltype(curlB)>, Eions_t, Box_t>{curlB, E, Eions,
                                                                              boxes, inner};
    }

    void kernel(auto&& run) const
    {
        run([eta = eta_] DAMN_ALL(auto& it, auto const c, auto const& ijk) {
            auto in = ijk;
            for (std::size_t d = 0; d < in.size(); ++d)
            {
                if (in[d] < it.inner[c].lower[d])
                    in[d] = it.inner[c].lower[d];
                if (in[d] > it.inner[c].upper[d])
                    in[d] = it.inner[c].upper[d];
            }
            if (c == 0)
                it.Eions[0](ijk) = it.E[0](ijk) - eta * it.curl.x(in);
            else if (c == 1)
                it.Eions[1](ijk) = it.E[1](ijk) - eta * it.curl.y(in);
            else
                it.Eions[2](ijk) = it.E[2](ijk) - eta * it.curl.z(in);
        });
    }

private:
    double eta_ = 0;
};

} // namespace plamn::core

#endif /* PLAMN_CORE_NUMERICS_ION_FRICTION_ION_FRICTION_TRANSFORMER_HPP */
