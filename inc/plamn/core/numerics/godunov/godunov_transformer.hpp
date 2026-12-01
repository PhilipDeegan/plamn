#ifndef PLAMN_CORE_NUMERICS_GODUNOV_GODUNOV_TRANSFORMER_HPP
#define PLAMN_CORE_NUMERICS_GODUNOV_GODUNOV_TRANSFORMER_HPP

#include "plamn/core/data/field/field_tiles.hpp"
#include "plamn/core/data/grid/detail/detail.hpp"
#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/numerics/field_transform.hpp"
#include "plamn/core/numerics/godunov/godunov_face.hpp"
#include "plamn/core/numerics/godunov/hll.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (gpu::Vec_t, gpu::TileLauncher: GPU builds)
#include "damn/core/geometry/box.hpp"
#include "damn/core/memory/allocators.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace plamn::core
{

// what one region (a patch, a tile) needs: plain views, device copyable
template<typename Face_t, typename Field_t, typename VecField_t, typename Box_t>
struct GodunovTile
{
    Face_t face;
    Field_t rho;
    VecField_t V, B;
    Field_t P, F_rho;
    VecField_t F_rhoV;
    Field_t F_Etot;
    VecField_t vt;
    Field_t aL, aR, dL, dR;
    std::array<Box_t, 1> boxes;
};
// Hall's: J in, the faces' current and rho averages (jt, rhot) out besides
template<typename Face_t, typename Field_t, typename VecField_t, typename Box_t>
struct GodunovHallTile : GodunovTile<Face_t, Field_t, VecField_t, Box_t>
{
    VecField_t J, jt;
    Field_t rhot;
};


// the fluxes and upwind constrained transport inputs of every face of direction dir, from the
//  primitive fields: GodunovFace per face on the domain box of the direction's face quantity,
//  grown by the reconstruction's ghosts in the transverse directions; where and how it runs:
//  field_transform.hpp
template<typename Reconstruction, typename Riemann = RusanovRiemann>
class GodunovTransformer
{
    using Face_t = GodunovFace<Reconstruction, Riemann>;

public:
    explicit GodunovTransformer(double const gamma)
        : face_{gamma}
    {
    }

    template<std::size_t dir>
    static auto box_for(auto const& layout, auto const& F_rho)
    {
        auto const domain = domain_box(layout, F_rho);
        using Box_t       = std::decay_t<decltype(domain)>;
        using Type        = std::decay_t<decltype(domain.lower[0])>;
        std::array<Type, Box_t::dimension> by{};
        for (std::size_t d = 0; d < Box_t::dimension; ++d)
            by[d] = d == dir ? 0 : Reconstruction::nghosts;
        return damn::core::grow(domain, by);
    }

    template<std::size_t dir, typename Field, typename VecField>
    void operator()(auto const& layout, Field const& rho, VecField const& V, VecField const& B,
                    Field const& P, Field& F_rho, VecField& F_rhoV, Field& F_Etot, VecField& vt,
                    Field& aL, Field& aR, Field& dL, Field& dR) const
    {
        field_transform::on_patch(Dir<dir>{face_}, layout, rho, V, B, P, F_rho, F_rhoV, F_Etot, vt,
                                  aL, aR, dL, dR);
    }

    // Hall: as operator(), J in, the faces' current and rho averages (jt, rhot) out for the
    //  constrained transport; untiled fields only (the tiled / GPU paths: not yet)
    template<std::size_t dir, typename Field, typename VecField>
    void hall(auto const& layout, Field const& rho, VecField const& V, VecField const& B,
              Field const& P, VecField const& J, Field& F_rho, VecField& F_rhoV, Field& F_Etot,
              VecField& vt, Field& aL, Field& aR, Field& dL, Field& dR, VecField& jt,
              Field& rhot) const
    {
        static_assert(not is_field_tile_set_v<Field>, "plamn: Hall MHD on tiles: not yet");
        field_transform::on_patch(HallDir<dir>{face_}, layout, rho, V, B, P, F_rho, F_rhoV, F_Etot,
                                  vt, aL, aR, dL, dR, J, jt, rhot);
    }

    template<std::size_t dir>
    void on_tile(std::size_t const ti, auto const& rho, auto const& V, auto const& B, auto const& P,
                 auto& F_rho, auto& F_rhoV, auto& F_Etot, auto& vt, auto& aL, auto& aR, auto& dL,
                 auto& dR) const
    {
        field_transform::on_tile(Dir<dir>{face_}, ti, rho, V, B, P, F_rho, F_rhoV, F_Etot, vt, aL,
                                 aR, dL, dR);
    }

private:
    // the faces of direction dir
    template<std::size_t dir>
    struct Dir
    {
        Face_t face;

        template<typename F_t, typename V_t, typename Fo_t, typename Vo_t>
        auto item(auto const& layout, F_t const& rho, V_t const& V, V_t const& B, F_t const& P,
                  Fo_t const& F_rho, Vo_t const& F_rhoV, Fo_t const& F_Etot, Vo_t const& vt,
                  Fo_t const& aL, Fo_t const& aR, Fo_t const& dL, Fo_t const& dR) const
        {
            auto const box = box_for<dir>(layout, F_rho);
            return GodunovTile<Face_t, Fo_t, Vo_t, std::decay_t<decltype(box)>>{
                face, rho, V, B, P, F_rho, F_rhoV, F_Etot, vt, aL, aR, dL, dR, {box}};
        }

        static void kernel(auto&& run)
        {
            run([] DAMN_ALL(auto& it, auto const, auto const& ijk) {
                Face_t::store(ijk, it.face.template operator()<dir>(ijk, it.rho, it.V, it.B, it.P),
                              it.F_rho, it.F_rhoV, it.F_Etot, it.vt, it.aL, it.aR, it.dL, it.dR);
            });
        }
    };

    template<std::size_t dir>
    struct HallDir
    {
        Face_t face;

        template<typename F_t, typename V_t, typename Fo_t, typename Vo_t>
        auto item(auto const& layout, F_t const& rho, V_t const& V, V_t const& B, F_t const& P,
                  Fo_t const& F_rho, Vo_t const& F_rhoV, Fo_t const& F_Etot, Vo_t const& vt,
                  Fo_t const& aL, Fo_t const& aR, Fo_t const& dL, Fo_t const& dR, V_t const& J,
                  Vo_t const& jt, Fo_t const& rhot) const
        {
            auto const box = box_for<dir>(layout, F_rho);
            using Item_t   = GodunovHallTile<Face_t, Fo_t, Vo_t, std::decay_t<decltype(box)>>;
            return Item_t{{face, rho, V, B, P, F_rho, F_rhoV, F_Etot, vt, aL, aR, dL, dR, {box}},
                          J,
                          jt,
                          rhot};
        }

        static void kernel(auto&& run)
        {
            run([] DAMN_ALL(auto& it, auto const, auto const& ijk) {
                auto const r = it.face.template hall<dir>(ijk, it.rho, it.V, it.B, it.P, it.J);
                Face_t::store(ijk, r, it.F_rho, it.F_rhoV, it.F_Etot, it.vt, it.aL, it.aR, it.dL,
                              it.dR);
                Face_t::store_hall(ijk, r, it.jt, it.rhot);
            });
        }
    };

    Face_t face_;
};

} // namespace plamn::core

#endif /* PLAMN_CORE_NUMERICS_GODUNOV_GODUNOV_TRANSFORMER_HPP */
