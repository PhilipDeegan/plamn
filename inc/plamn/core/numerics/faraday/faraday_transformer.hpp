#ifndef PLAMN_CORE_NUMERICS_FARADAY_FARADAY_TRANSFORMER_HPP
#define PLAMN_CORE_NUMERICS_FARADAY_FARADAY_TRANSFORMER_HPP

#include "plamn/core/numerics/differential_operators.hpp"
#include "plamn/core/numerics/faraday/faraday.hpp"
#include "plamn/core/numerics/field_transform.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (gpu::Vec_t, gpu::TileLauncher: GPU builds)
#include "damn/core/exec/kernels/region_chunks.hpp" // IWYU pragma: keep (run_gpu: GPU builds)
#include "damn/core/geometry/centered_box.hpp"

#include "mkn/kul/for.hpp"

#include <array>
#include <cstddef>
#include <type_traits>

namespace plamn::core
{

// what one region (a patch, a tile) needs: plain views, device copyable
template<typename Curl_t, typename VecField_t, typename Box_t>
struct FaradayTile
{
    Curl_t curl;
    VecField_t B, Bnew;
    std::array<Box_t, 3> boxes;
};


// Bnew = B - dt curl(E), Faraday per point on the domain box of each Bnew component; where and how
//  it runs: field_transform.hpp. Bnew ghosts between tiles are not synced (sync_inner_ghosts).
//  B and Bnew may be the same vecfield (corrector): curl(E) does not read B
class FaradayTransformer
{
public:
    FaradayTransformer() = default;
    explicit FaradayTransformer(double const dt)
        : dt_{dt}
    {
    }

    template<typename Layout>
    static auto box_for(Layout const& layout, auto const& Bnc)
    {
        auto constexpr static dim = Layout::dimension;
        return local_domain_box(layout.cells, centering_of<dim>(Bnc),
                                Layout::options.field_ghost_width);
    }

    template<typename Layout, typename VecField>
    void operator()(Layout const& layout, VecField const& B, VecField const& E, VecField& Bnew,
                    double const dt) const
    {
        field_transform::on_patch(FaradayTransformer{dt}, layout, B, E, Bnew);
    }
    void on_tile(std::size_t const ti, auto const& B, auto const& E, auto& Bnew,
                 double const dt) const
    {
        field_transform::on_tile(FaradayTransformer{dt}, ti, B, E, Bnew);
    }

    template<typename Layout, typename B_t, typename E_t, typename Bnew_t>
    static auto item(Layout const& layout, B_t const& B, E_t const& E, Bnew_t const& Bnew)
    {
        auto const boxes
            = mkn::kul::for_N_make_array<3>([&](auto c) { return box_for(layout, Bnew[c]); });
        auto const curlE = curl(layout, E);
        using Box_t      = std::decay_t<decltype(boxes)>::value_type;
        return FaradayTile<std::decay_t<decltype(curlE)>, Bnew_t, Box_t>{curlE, B, Bnew, boxes};
    }

    void kernel(auto&& run) const
    {
        run([dt = dt_] DAMN_ALL(auto& it, auto const c, auto const& ijk) {
            if (c == 0)
                Faraday{}(ijk, it.Bnew[0], it.B[0], it.curl.x, dt);
            else if (c == 1)
                Faraday{}(ijk, it.Bnew[1], it.B[1], it.curl.y, dt);
            else
                Faraday{}(ijk, it.Bnew[2], it.B[2], it.curl.z, dt);
        });
    }

private:
    double dt_ = 0;
};

} // namespace plamn::core

#endif /* PLAMN_CORE_NUMERICS_FARADAY_FARADAY_TRANSFORMER_HPP */
