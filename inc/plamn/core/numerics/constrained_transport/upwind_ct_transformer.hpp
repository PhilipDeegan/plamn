#ifndef PLAMN_CORE_NUMERICS_CONSTRAINED_TRANSPORT_UPWIND_CT_TRANSFORMER_HPP
#define PLAMN_CORE_NUMERICS_CONSTRAINED_TRANSPORT_UPWIND_CT_TRANSFORMER_HPP

#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/numerics/constrained_transport/upwind_ct.hpp"
#include "plamn/core/numerics/field_transform.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (gpu::Vec_t, gpu::TileLauncher: GPU builds)

#include "mkn/kul/for.hpp"

#include <array>
#include <cstddef>
#include <type_traits>

namespace plamn::core
{

// what one region (a patch, a tile) needs: plain views, device copyable
template<typename Field_t, typename VecField_t, typename Box_t>
struct UpwindCTTile
{
    VecField_t B, V, vtx;
    Field_t aLx, aRx, dLx, dRx;
    VecField_t vty;
    Field_t aLy, aRy, dLy, dRy;
    VecField_t vtz;
    Field_t aLz, aRz, dLz, dRz;
    VecField_t E;
    std::array<Box_t, 3> boxes;
};


// E on the edges by upwind constrained transport (UpwindCT), each component with an equation on
//  its domain box (ideal); where and how it runs: field_transform.hpp
//  V: the cell centred velocity (the primitive state's); x, y, z: each face direction's vt, aL,
//  aR, dL, dR (GodunovTransformer's outputs)
template<typename Reconstruction>
class UpwindCTTransformer
{
    using CT = UpwindCT<Reconstruction>;

public:
    static auto box_for(auto const& layout, auto const& Ec) { return domain_box(layout, Ec); }

    template<typename Field, typename VecField>
    void operator()(auto const& layout, VecField const& B, VecField const& V, VecField const& vtx,
                    Field const& aLx, Field const& aRx, Field const& dLx, Field const& dRx,
                    VecField const& vty, Field const& aLy, Field const& aRy, Field const& dLy,
                    Field const& dRy, VecField const& vtz, Field const& aLz, Field const& aRz,
                    Field const& dLz, Field const& dRz, VecField& E) const
    {
        field_transform::on_patch(Ideal{}, layout, B, V, vtx, aLx, aRx, dLx, dRx, vty, aLy, aRy,
                                  dLy, dRy, vtz, aLz, aRz, dLz, dRz, E);
    }

    // operator()'s arguments without the layout: B, V, x's, y's, z's CT fields, E
    template<typename... Args>
    void on_tile(std::size_t const ti, Args&&... args_then_E) const
    {
        field_transform::on_tile(Ideal{}, ti, args_then_E...);
    }

private:
    // every component on its domain box
    template<typename Layout>
    static auto boxes_(Layout const& layout, auto const& E)
    {
        return mkn::kul::for_N_make_array<3>([&](auto c) { return box_for(layout, E[c]); });
    }

    // fn(c) with c a compile time component, for the runtime one
    static void with_component(auto const c, auto&& fn) DAMN_ALL
    {
        mkn::kul::for_N<3>([&](auto ic) {
            if (c == ic)
                fn(ic);
        });
    }

    struct Ideal
    {
        template<typename Layout, typename V_t, typename F_t, typename E_t>
        static auto item(Layout const& layout, V_t const& B, V_t const& V, V_t const& vtx,
                         F_t const& aLx, F_t const& aRx, F_t const& dLx, F_t const& dRx,
                         V_t const& vty, F_t const& aLy, F_t const& aRy, F_t const& dLy,
                         F_t const& dRy, V_t const& vtz, F_t const& aLz, F_t const& aRz,
                         F_t const& dLz, F_t const& dRz, E_t const& E)
        {
            auto const boxes = boxes_(layout, E);
            using Item_t     = UpwindCTTile<F_t, E_t, typename decltype(boxes)::value_type>;
            return Item_t{B,   V,   vtx, aLx, aRx, dLx, dRx, vty, aLy,  aRy,
                          dLy, dRy, vtz, aLz, aRz, dLz, dRz, E,   boxes};
        }

        static void kernel(auto&& run)
        {
            run([] DAMN_ALL(auto& it, auto const c, auto const& ijk) {
                auto constexpr dim = std::decay_t<decltype(it.E)>::dimension;
                with_component(c, [&](auto ic) {
                    it.E[ic](ijk) = CT::template E<ic, dim>(
                        ijk, it.B, it.V, CTFace{it.vtx, it.aLx, it.aRx, it.dLx, it.dRx},
                        CTFace{it.vty, it.aLy, it.aRy, it.dLy, it.dRy},
                        CTFace{it.vtz, it.aLz, it.aRz, it.dLz, it.dRz});
                });
            });
        }
    };
};

} // namespace plamn::core

#endif /* PLAMN_CORE_NUMERICS_CONSTRAINED_TRANSPORT_UPWIND_CT_TRANSFORMER_HPP */
