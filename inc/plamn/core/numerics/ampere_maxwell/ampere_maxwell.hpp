#ifndef PLAMN_CORE_NUMERICS_AMPERE_MAXWELL_AMPERE_MAXWELL_HPP
#define PLAMN_CORE_NUMERICS_AMPERE_MAXWELL_AMPERE_MAXWELL_HPP

#include "plamn/core/numerics/differential_operators.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/field_transform.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (gpu::Vec_t, gpu::TileLauncher: GPU builds)
#include "damn/core/exec/kernels/region_chunks.hpp" // IWYU pragma: keep (run_gpu: GPU builds)

#include "mkn/kul/for.hpp"

#include <array>
#include <cstddef>
#include <type_traits>

// E += dt (c/V_A)^2 (curl B - J): Ampere-Maxwell in normalized units, the fully kinetic model's E
//  (doc/core/numerics/ampere_maxwell.md)

namespace plamn::core
{
// one component at one point: curlBc is that component of curl(layout, B), coef dt (c/V_A)^2
struct AmpereMaxwell
{
    void operator()(auto const& ijk, auto& Ec, auto const& Jc, auto const& curlBc,
                    double const coef) const DAMN_ALL
    {
        Ec(ijk) += coef * (curlBc(ijk) - Jc(ijk));
    }
};

// what one region (a patch, a tile) needs: plain views, device copyable
template<typename Curl_t, typename VecField_t, typename Box_t>
struct AmpereMaxwellTile
{
    Curl_t curl;
    VecField_t J, E;
    std::array<Box_t, 3> boxes;
};

// AmpereMaxwell per point on the domain box of each E component, its ghosts left to the ghost
//  fill; where and how it runs: field_transform.hpp
class AmpereMaxwellTransformer
{
public:
    AmpereMaxwellTransformer() = default;
    explicit AmpereMaxwellTransformer(double const coef)
        : coef_{coef}
    {
    }

    template<typename Layout>
    static auto box_for(Layout const& layout, auto const& Ec)
    {
        auto constexpr static dim = Layout::dimension;
        return local_domain_box(layout.cells, centering_of<dim>(Ec),
                                Layout::options.field_ghost_width);
    }

    // c2: (c/V_A)^2
    template<typename Layout, typename VecField>
    void operator()(Layout const& layout, VecField const& B, VecField const& J, VecField& E,
                    double const dt, double const c2) const
    {
        damn::core::field_transform::on_patch(AmpereMaxwellTransformer{dt * c2}, layout, B, J, E);
    }
    void on_tile(std::size_t const ti, auto const& B, auto const& J, auto& E, double const dt,
                 double const c2) const
    {
        damn::core::field_transform::on_tile(AmpereMaxwellTransformer{dt * c2}, ti, B, J, E);
    }

    template<typename Layout, typename B_t, typename J_t, typename E_t>
    static auto item(Layout const& layout, B_t const& B, J_t const& J, E_t const& E)
    {
        auto const boxes
            = mkn::kul::for_N_make_array<3>([&](auto c) { return box_for(layout, E[c]); });
        auto const curlB = curl(layout, B);
        using Box_t      = std::decay_t<decltype(boxes)>::value_type;
        return AmpereMaxwellTile<std::decay_t<decltype(curlB)>, E_t, Box_t>{curlB, J, E, boxes};
    }

    void kernel(auto&& run) const
    {
        run([coef = coef_] DAMN_ALL(auto& it, auto const c, auto const& ijk) {
            if (c == 0)
                AmpereMaxwell{}(ijk, it.E[0], it.J[0], it.curl.x, coef);
            else if (c == 1)
                AmpereMaxwell{}(ijk, it.E[1], it.J[1], it.curl.y, coef);
            else
                AmpereMaxwell{}(ijk, it.E[2], it.J[2], it.curl.z, coef);
        });
    }

private:
    double coef_ = 0;
};

} // namespace plamn::core

#endif /* PLAMN_CORE_NUMERICS_AMPERE_MAXWELL_AMPERE_MAXWELL_HPP */
