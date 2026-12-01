#ifndef PLAMN_CORE_NUMERICS_PRIMITIVE_CONSERVATIVE_PRIMITIVE_CONSERVATIVE_TRANSFORMER_HPP
#define PLAMN_CORE_NUMERICS_PRIMITIVE_CONSERVATIVE_PRIMITIVE_CONSERVATIVE_TRANSFORMER_HPP

#include "plamn/core/data/field/field_tiles.hpp"
#include "plamn/core/data/grid/detail/detail.hpp"
#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/numerics/field_transform.hpp"
#include "plamn/core/numerics/primitive_conservative/primitive_conservative.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (gpu::Vec_t, gpu::TileLauncher: GPU builds)
#include "damn/core/memory/allocators.hpp"

#include <cstddef>
#include <stdexcept>

namespace plamn::core
{

// what one region (a patch, a tile) needs: plain views, device copyable
template<typename Field_t, typename VecField_t, typename Box_t>
struct ConvertTile
{
    Field_t a0;
    VecField_t v0, B;
    Field_t a1;
    VecField_t v1;
    Field_t a2;
    std::array<Box_t, 1> boxes;
};


// to_conservative: rho, V, B, P -> rhoV, Etot; to_primitive: rho, rhoV, B, Etot -> V, P
//  per cell (ToConservative / ToPrimitive) on the ghost box of rho; where and how it runs:
//  field_transform.hpp
class PrimitiveConservativeTransformer
{
public:
    explicit PrimitiveConservativeTransformer(double const gamma)
        : gamma_{gamma}
    {
    }

    static auto box_for(auto const& layout, auto const& rho) { return ghost_box(layout, rho); }

    void to_conservative(auto const& layout, auto const& rho, auto const& V, auto const& B,
                         auto const& P, auto& rhoV, auto& Etot) const
    {
        field_transform::on_patch(Convert<ToConservative>{{gamma_}}, layout, rho, V, B, P, rhoV,
                                  Etot);
    }

    void to_primitive(auto const& layout, auto const& rho, auto const& rhoV, auto const& B,
                      auto const& Etot, auto& V, auto& P) const
    {
        field_transform::on_patch(Convert<ToPrimitive>{{gamma_}}, layout, rho, rhoV, B, Etot, V, P);
    }

    void to_conservative_on_tile(std::size_t const ti, auto const& rho, auto const& V,
                                 auto const& B, auto const& P, auto& rhoV, auto& Etot) const
    {
        field_transform::on_tile(Convert<ToConservative>{{gamma_}}, ti, rho, V, B, P, rhoV, Etot);
    }

    void to_primitive_on_tile(std::size_t const ti, auto const& rho, auto const& rhoV,
                              auto const& B, auto const& Etot, auto& V, auto& P) const
    {
        field_transform::on_tile(Convert<ToPrimitive>{{gamma_}}, ti, rho, rhoV, B, Etot, V, P);
    }

private:
    // fn(ijk, a0, v0, B, a1, v1, a2): a0, v0, B, a1 in, v1, a2 out
    template<typename Fn>
    struct Convert
    {
        Fn fn;

        template<typename F_t, typename V_t, typename Vout_t, typename Fout_t>
        static auto item(auto const& layout, F_t const& a0, V_t const& v0, V_t const& B,
                         F_t const& a1, Vout_t const& v1, Fout_t const& a2)
        {
            auto const box = box_for(layout, a0);
            return ConvertTile<Fout_t, Vout_t, decltype(box)>{a0, v0, B, a1, v1, a2, {box}};
        }

        void kernel(auto&& run) const
        {
            run([fn = fn] DAMN_ALL(auto& it, auto const, auto const& ijk) {
                fn(ijk, it.a0, it.v0, it.B, it.a1, it.v1, it.a2);
            });
        }
    };

    double gamma_;
};

} // namespace plamn::core

#endif /* PLAMN_CORE_NUMERICS_PRIMITIVE_CONSERVATIVE_PRIMITIVE_CONSERVATIVE_TRANSFORMER_HPP */
