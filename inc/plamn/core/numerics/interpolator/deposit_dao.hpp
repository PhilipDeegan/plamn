#ifndef PLAMN_CORE_NUMERICS_INTERPOLATOR_DEPOSIT_DAO_HPP
#define PLAMN_CORE_NUMERICS_INTERPOLATOR_DEPOSIT_DAO_HPP

// the device deposits' arguments (Interpolating's kernels), views for one call (_rt): the
//  launch lambda's copies by reference. Each kernel takes its DAO, and is callable with the
//  plain arguments in member order (its forwarding overload builds the DAO, as MKN_KUL_DAO_FN
//  would but for the kernels' explicit template arguments). One parameter: [[maybe_unused]] in
//  builds without a device, where the kernels' bodies are compiled out

#include <cstddef>

namespace plamn::core
{
// on_tiles: a block per tile
template<typename Particles_t, typename Flux_t, typename Rho_t>
struct OnTilesDAO_rt
{
    Particles_t& particles;
    Flux_t& flux;
    Rho_t& rho;
    double coef = 1.;
};

// on_tile_cells: a block per (tile, cell), threads striding the cell
template<typename Particles_t, typename Flux_t, typename Rho_t>
struct OnTileCellsDAO_rt
{
    Particles_t& particles;
    Flux_t& flux;
    Rho_t& rho;
    std::size_t threads = 0;
    double coef         = 1.;
};

// box_kernel: a block per cell of the particles' box
template<typename Particles_t, typename Layout_t, typename Flux_t, typename Rho_t>
struct BoxKernelDAO_rt
{
    Particles_t& particles;
    Layout_t& layout;
    Flux_t& flux;
    Rho_t& rho;
    double coef = 1.;
};

// on_tiles_push_deposit: the push's fields and steps, then the deposit's
template<typename Particles_t, typename Electromag_t, typename Flux_t, typename Rho_t,
         typename Box_t, typename HalfDt_t>
struct PushDepositDAO_rt
{
    Particles_t& particles;
    Electromag_t& electromag;
    Flux_t& flux;
    Rho_t& rho;
    Box_t& filter_box;
    double coef1;
    HalfDt_t& halfdt;
    double coef = 1.;
};

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_INTERPOLATOR_DEPOSIT_DAO_HPP
