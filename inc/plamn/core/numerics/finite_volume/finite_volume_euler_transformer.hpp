#ifndef PLAMN_CORE_NUMERICS_FINITE_VOLUME_FINITE_VOLUME_EULER_TRANSFORMER_HPP
#define PLAMN_CORE_NUMERICS_FINITE_VOLUME_FINITE_VOLUME_EULER_TRANSFORMER_HPP

#include "plamn/core/data/field/field_tiles.hpp"
#include "plamn/core/data/grid/detail/detail.hpp"
#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/numerics/field_transform.hpp"
#include "plamn/core/numerics/finite_volume/finite_volume_euler.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (gpu::Vec_t, gpu::TileLauncher: GPU builds)
#include "damn/core/memory/allocators.hpp"

#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace plamn::core
{

// what one region (a patch, a tile) needs: plain views, device copyable
template<typename Fve_t, typename Field_t, typename Box_t>
struct FiniteVolumeEulerTile
{
    Fve_t fve;
    Field_t U, Fx, Fy, Fz, Unew;
    std::array<Box_t, 1> boxes;
};


// Unew = U - dt div(F) for one conserved field on its domain box (FiniteVolumeEuler per cell);
//  called per conserved quantity (rho, rhoV components, Etot); where and how it runs:
//  field_transform.hpp. Fx, Fy, Fz: its face fluxes per direction (those of directions >= dim are
//  not read). U and Unew may be the same field: a cell only reads its own U
class FiniteVolumeEulerTransformer
{
public:
    FiniteVolumeEulerTransformer() = default;
    explicit FiniteVolumeEulerTransformer(double const dt)
        : dt_{dt}
    {
    }

    static auto box_for(auto const& layout, auto const& Unew) { return domain_box(layout, Unew); }

    template<typename Field>
    void operator()(auto const& layout, double const dt, Field const& U, Field const& Fx,
                    Field const& Fy, Field const& Fz, Field& Unew) const
    {
        field_transform::on_patch(FiniteVolumeEulerTransformer{dt}, layout, U, Fx, Fy, Fz, Unew);
    }
    void on_tile(std::size_t const ti, double const dt, auto const& U, auto const& Fx,
                 auto const& Fy, auto const& Fz, auto& Unew) const
    {
        field_transform::on_tile(FiniteVolumeEulerTransformer{dt}, ti, U, Fx, Fy, Fz, Unew);
    }

    template<typename Layout, typename F_t, typename Fnew_t>
    auto item(Layout const& layout, F_t const& U, F_t const& Fx, F_t const& Fy, F_t const& Fz,
              Fnew_t const& Unew) const
    {
        auto const fve = FiniteVolumeEuler<Layout::dimension>::from(layout, dt_);
        auto const box = box_for(layout, Unew);
        return FiniteVolumeEulerTile<std::decay_t<decltype(fve)>, Fnew_t, decltype(box)>{
            fve, U, Fx, Fy, Fz, Unew, {box}};
    }

    static void kernel(auto&& run)
    {
        run([] DAMN_ALL(auto& it, auto const, auto const& ijk) {
            it.Unew(ijk) = it.fve(ijk, it.U, it.Fx, it.Fy, it.Fz);
        });
    }

private:
    double dt_ = 0;
};

} // namespace plamn::core

#endif /* PLAMN_CORE_NUMERICS_FINITE_VOLUME_FINITE_VOLUME_EULER_TRANSFORMER_HPP */
