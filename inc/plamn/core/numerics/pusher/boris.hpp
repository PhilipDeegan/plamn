#ifndef PLAMN_CORE_PUSHER_BORIS_HPP
#define PLAMN_CORE_PUSHER_BORIS_HPP

#include "plamn/core/data/grid/ghost_width_calculator.hpp"

#include "damn/core/def.hpp" // DAMN_ALWAYS_INLINE
#include "damn/core/def/damn_config.hpp"
#include "damn/core/memory/allocators.hpp"

#include "mkn/kul/throw.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <exception>

namespace plamn::core::boris
{
struct MoveTwoCellException : std::exception
{
    MoveTwoCellException(double const d, double const v)
        : delta{d}
        , vel{v}
    {
    }

    double delta, vel;
};


// a V from a double: its own conversion; lane types (mkn::avx) specialise it where they are
//  defined
template<typename V>
struct Splat
{
    DAMN_ALWAYS_INLINE static V of(double const x) DAMN_ALL { return static_cast<V>(x); }
};


// the Boris steps on values, whatever they are (a particle's doubles, lanes of particles): the
//  equations only. Where the values come from and go to, masks, checks: the caller's, around the
//  call (the per particle ones below, a layout's push)

// a half step along one direction: delta becomes the fraction of x = delta + h v, the cells moved
//  (floor(x)) returned; x is their sum, exactly, for the caller's half push limit check
template<typename V>
DAMN_ALWAYS_INLINE V advance(V& delta, V const& v, V const& h) DAMN_ALL
{
    using std::floor;
    V const x = delta + h * v;
    V const f = floor(x);
    delta     = x - f;
    return f;
}

// the velocity: both half pushes of the electric field and the magnetic rotation, coef1 the
//  population's charge dt / 2 mass
template<typename V>
DAMN_ALWAYS_INLINE void accelerate(std::array<V, 3>& v, std::array<V, 3> const& E,
                                   std::array<V, 3> const& B, V const& coef1) DAMN_ALL
{
    V const one = Splat<V>::of(1.), two = Splat<V>::of(2.);

    // 1st half push of the electric field
    V const vx1 = v[0] + coef1 * E[0], vy1 = v[1] + coef1 * E[1], vz1 = v[2] + coef1 * E[2];

    V const rx = coef1 * B[0], ry = coef1 * B[1], rz = coef1 * B[2];
    V const rx2 = rx * rx, ry2 = ry * ry, rz2 = rz * rz;
    V const rxry = rx * ry, rxrz = rx * rz, ryrz = ry * rz;

    V const invDet = one / (one + rx2 + ry2 + rz2);

    // m = invDet*(I + r*r - r x I) - I where x denotes the cross product
    V const mxx = one + rx2 - ry2 - rz2, mxy = two * (rxry + rz), mxz = two * (rxrz - ry);
    V const myx = two * (rxry - rz), myy = one + ry2 - rx2 - rz2, myz = two * (ryrz + rx);
    V const mzx = two * (rxrz + ry), mzy = two * (ryrz - rx), mzz = one + rz2 - rx2 - ry2;

    // the magnetic rotation, then the 2nd half push of the electric field
    v[0] = (mxx * vx1 + mxy * vy1 + mxz * vz1) * invDet + coef1 * E[0];
    v[1] = (myx * vx1 + myy * vy1 + myz * vz1) * invDet + coef1 * E[1];
    v[2] = (mzx * vx1 + mzy * vy1 + mzz * vz1) * invDet + coef1 * E[2];
}


// a particle's half step: its delta and cell moved, past the half push limit thrown (host)
// always inlined: called per particle twice per push, out of line it costs a call and the
//  particle's fields are reloaded through memory (gcc's LTO kept it out of line)
template<auto alloc, typename Particle_t, typename Float, std::size_t dim>
[[gnu::always_inline]] inline auto static advance(
    Particle_t& p, std::array<Float, dim> const& halfDtOverDl) DAMN_ALL
{
    auto newCell = p.iCell();
    for (std::size_t iDim = 0; iDim < dim; ++iDim)
    {
        Float delta   = p.delta()[iDim];
        Float const v = p.v()[iDim];
        Float const f = advance(delta, v, static_cast<Float>(halfDtOverDl[iDim]));
        if constexpr (alloc == damn::AllocatorMode::CPU)
            if (std::abs(f + delta) > particle_half_push_limit)
                mkn::kul::throw_exception<MoveTwoCellException>(f + delta, v);
        p.delta()[iDim] = delta;
        newCell[iDim]   = static_cast<int>(f + p.iCell()[iDim]);
    }

    return newCell;
}

// a particle's velocity, E and B at it
template<typename Particle, typename ParticleEB, typename Float>
[[gnu::always_inline]] inline void accelerate(Particle& p, ParticleEB const& eb,
                                              Float const coef1) DAMN_ALL
{
    auto const& [pE, pB]        = eb;
    auto const& [pEx, pEy, pEz] = pE;
    auto const& [pBx, pBy, pBz] = pB;
    std::array<Float, 3> v{p.v()[0], p.v()[1], p.v()[2]};
    accelerate(v, std::array<Float, 3>{pEx, pEy, pEz}, std::array<Float, 3>{pBx, pBy, pBz}, coef1);
    p.v()[0] = v[0];
    p.v()[1] = v[1];
    p.v()[2] = v[2];
}


} // namespace plamn::core::boris


#endif // PLAMN_CORE_PUSHER_BORIS_HPP
