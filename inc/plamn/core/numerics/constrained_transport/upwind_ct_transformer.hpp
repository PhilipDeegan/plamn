#ifndef PLAMN_CORE_NUMERICS_CONSTRAINED_TRANSPORT_UPWIND_CT_TRANSFORMER_HPP
#define PLAMN_CORE_NUMERICS_CONSTRAINED_TRANSPORT_UPWIND_CT_TRANSFORMER_HPP

#include "plamn/core/data/field/field_tiles.hpp"
#include "plamn/core/data/grid/detail/detail.hpp"
#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/numerics/constrained_transport/upwind_ct.hpp"
#include "plamn/core/numerics/field_transform.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (gpu::Vec_t, gpu::TileLauncher: GPU builds)
#include "damn/core/memory/allocators.hpp"

#include "mkn/kul/for.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace plamn::core
{

// what one region (a patch, a tile) needs: plain views, device copyable
template<typename Field_t, typename VecField_t, typename Box_t>
struct UpwindCTTile
{
    VecField_t B, vtx;
    Field_t aLx, aRx, dLx, dRx;
    VecField_t vty;
    Field_t aLy, aRy, dLy, dRy;
    VecField_t vtz;
    Field_t aLz, aRz, dLz, dRz;
    VecField_t E;
    std::array<Box_t, 3> boxes;
};
// Hall's: each face direction's jt, rhot besides
template<typename Field_t, typename VecField_t, typename Box_t>
struct UpwindCTHallTile : UpwindCTTile<Field_t, VecField_t, Box_t>
{
    VecField_t jtx, jty, jtz;
    Field_t rhotx, rhoty, rhotz;
};


// E on the edges by upwind constrained transport (UpwindCT), each component with an equation on
//  its domain box (ideal); where and how it runs: field_transform.hpp
//  x, y, z: each face direction's vt, aL, aR, dL, dR (GodunovTransformer's outputs)
template<typename Reconstruction>
class UpwindCTTransformer
{
    using CT = UpwindCT<Reconstruction>;

public:
    static auto box_for(auto const& layout, auto const& Ec) { return domain_box(layout, Ec); }

    template<typename Field, typename VecField>
    void operator()(auto const& layout, VecField const& B, VecField const& vtx, Field const& aLx,
                    Field const& aRx, Field const& dLx, Field const& dRx, VecField const& vty,
                    Field const& aLy, Field const& aRy, Field const& dLy, Field const& dRy,
                    VecField const& vtz, Field const& aLz, Field const& aRz, Field const& dLz,
                    Field const& dRz, VecField& E) const
    {
        field_transform::on_patch(Ideal{}, layout, B, vtx, aLx, aRx, dLx, dRx, vty, aLy, aRy, dLy,
                                  dRy, vtz, aLz, aRz, dLz, dRz, E);
    }

    // Hall: as operator(), E_hall (the faces' jt, rhot read); x, y, z: each face direction's
    //  CTFace with its jt, rhot set; untiled fields only (tiles / GPU: not yet)
    template<typename Face>
    void hall(auto const& layout, auto const& B, Face const& x, Face const& y, Face const& z,
              auto& E) const
    {
        static_assert(not is_field_tile_set_v<std::decay_t<decltype(x.aL)>>,
                      "plamn: Hall MHD on tiles: not yet");
        field_transform::on_patch(Hall{}, layout, B, x.vt, x.aL, x.aR, x.dL, x.dR, y.vt, y.aL, y.aR,
                                  y.dL, y.dR, z.vt, z.aL, z.aR, z.dL, z.dR, E, *x.jt, *y.jt, *z.jt,
                                  *x.rhot, *y.rhot, *z.rhot);
    }

    // operator()'s arguments without the layout: B, x's, y's, z's CT fields, E
    template<typename... Args>
    void on_tile(std::size_t const ti, Args&&... args_then_E) const
    {
        field_transform::on_tile(Ideal{}, ti, args_then_E...);
    }

private:
    // the components with an equation in dim on their domain box, the others an empty box
    template<typename Layout>
    static auto boxes_(Layout const& layout, auto const& E)
    {
        auto constexpr static dim = Layout::dimension;
        return mkn::kul::for_N_make_array<3>([&](auto c) {
            auto box = box_for(layout, E[c]);
            if constexpr (!CT::template has_equation<c, dim>)
                box.upper[0] = box.lower[0] - 1; // shape 0
            return box;
        });
    }

    // fn(c) with c a compile time component, for the runtime one
    template<std::size_t dim>
    static void with_component(auto const c, auto&& fn)
    {
        mkn::kul::for_N<3>([&](auto ic) {
            if constexpr (CT::template has_equation<ic, dim>)
                if (c == ic)
                    fn(ic);
        });
    }

    struct Ideal
    {
        template<typename Layout, typename V_t, typename F_t, typename E_t>
        static auto item(Layout const& layout, V_t const& B, V_t const& vtx, F_t const& aLx,
                         F_t const& aRx, F_t const& dLx, F_t const& dRx, V_t const& vty,
                         F_t const& aLy, F_t const& aRy, F_t const& dLy, F_t const& dRy,
                         V_t const& vtz, F_t const& aLz, F_t const& aRz, F_t const& dLz,
                         F_t const& dRz, E_t const& E)
        {
            auto const boxes = boxes_(layout, E);
            using Item_t     = UpwindCTTile<F_t, E_t, typename decltype(boxes)::value_type>;
            return Item_t{B,   vtx, aLx, aRx, dLx, dRx, vty, aLy, aRy,
                          dLy, dRy, vtz, aLz, aRz, dLz, dRz, E,   boxes};
        }

        static void kernel(auto&& run)
        {
            run([] DAMN_ALL(auto& it, auto const c, auto const& ijk) {
                auto constexpr dim = std::decay_t<decltype(it.E)>::dimension;
                with_component<dim>(c, [&](auto ic) {
                    it.E[ic](ijk) = CT::template E<ic, dim>(
                        ijk, it.B, CTFace{it.vtx, it.aLx, it.aRx, it.dLx, it.dRx},
                        CTFace{it.vty, it.aLy, it.aRy, it.dLy, it.dRy},
                        CTFace{it.vtz, it.aLz, it.aRz, it.dLz, it.dRz});
                });
            });
        }
    };

    struct Hall
    {
        template<typename Layout, typename V_t, typename F_t, typename E_t, typename J_t,
                 typename R_t>
        static auto item(Layout const& layout, V_t const& B, V_t const& vtx, F_t const& aLx,
                         F_t const& aRx, F_t const& dLx, F_t const& dRx, V_t const& vty,
                         F_t const& aLy, F_t const& aRy, F_t const& dLy, F_t const& dRy,
                         V_t const& vtz, F_t const& aLz, F_t const& aRz, F_t const& dLz,
                         F_t const& dRz, E_t const& E, J_t const& jtx, J_t const& jty,
                         J_t const& jtz, R_t const& rhotx, R_t const& rhoty, R_t const& rhotz)
        {
            auto const boxes = boxes_(layout, E);
            using Item_t     = UpwindCTHallTile<F_t, E_t, typename decltype(boxes)::value_type>;
            return Item_t{{B, vtx, aLx, aRx, dLx, dRx, vty, aLy, aRy, dLy, dRy, vtz, aLz, aRz, dLz,
                           dRz, E, boxes},
                          jtx,
                          jty,
                          jtz,
                          rhotx,
                          rhoty,
                          rhotz};
        }

        static void kernel(auto&& run)
        {
            run([] DAMN_ALL(auto& it, auto const c, auto const& ijk) {
                auto constexpr dim = std::decay_t<decltype(it.E)>::dimension;
                with_component<dim>(c, [&](auto ic) {
                    it.E[ic](ijk) = CT::template E_hall<ic, dim>(
                        ijk, it.B,
                        CTFace{it.vtx, it.aLx, it.aRx, it.dLx, it.dRx, &it.jtx, &it.rhotx},
                        CTFace{it.vty, it.aLy, it.aRy, it.dLy, it.dRy, &it.jty, &it.rhoty},
                        CTFace{it.vtz, it.aLz, it.aRz, it.dLz, it.dRz, &it.jtz, &it.rhotz});
                });
            });
        }
    };
};

} // namespace plamn::core

#endif /* PLAMN_CORE_NUMERICS_CONSTRAINED_TRANSPORT_UPWIND_CT_TRANSFORMER_HPP */
