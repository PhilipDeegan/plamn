#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_MOVING_AVX_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_MOVING_AVX_HPP

// SoAChunked's push on lanes (utilities/lanes.hpp: plain, or mkn::avx's), AoS4SoAChunked's
//  staging too: doc/core/numerics/particles_synchronised_mover/moving/particles_moving.md

#include "plamn/core/data/grid/ghost_width_calculator.hpp"
#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/interpolator/cell_gather.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/def_moving.hpp"
#include "plamn/core/numerics/pusher/boris.hpp"
#include "plamn/core/utilities/lanes.hpp"

#include "damn/core/def.hpp"
#include "damn/core/def/detail/mkn_avx.hpp"

#include "mkn/kul/throw.hpp"

#include <array>
#include <cstdlib>
#include <type_traits>

namespace plamn::core
{
template<std::size_t dim, std::size_t size_>
struct SoAArray;

// SoAChunked: as SoA, the offsets are rebuilt after the post push sync (on_moved). CPU: its
//  own patch loop, batched in phases:
//  doc/core/numerics/particles_synchronised_mover/moving/particles_moving.md. Same particles in the
//  same order: the same results. GPU: the flat backend's
// lanes of doubles from a double, for boris.hpp's steps on values
template<std::size_t L>
struct boris::Splat<lanes::PlainV<L>>
{
    static auto of(double const x) { return lanes::Plain<L>::bc(x); }
};
#if DAMN_HAVE_MKN_AVX
template<std::size_t L>
struct boris::Splat<mkn::avx::Type<double, L>>
{
    static auto of(double const x) { return lanes::Avx<L>::bc(x); }
};
#endif

namespace boris::block
{
    // the columns of a block's slots: an array's own (SoAChunked: no cells, a slot's cell is its
    //  chunk's), or a staging buffer's (cells). delta and v as stored (particle_spec.hpp)
    template<std::size_t dim, bool cells_ = true, ParticleSpec spec = {}>
    struct Columns
    {
        static constexpr bool cells = cells_;
        double* w;
        int* c[dim];
        component_t<spec.delta>* d[dim];
        component_t<spec.v>* v[3];
    };

    MKN_KUL_FN_SIG_RET auto columns(auto& particles)
    {
        using Particles_t         = std::decay_t<decltype(particles)>;
        static constexpr auto dim = Particles_t::dimension;
        Columns<dim, Particles_t::cells_in_slots, Particles_t::spec> cols;
        cols.w = particles.weight().data();
        for (std::size_t k = 0; k < dim; ++k)
        {
            cols.c[k] = nullptr;
            cols.d[k] = particles.delta()[k].data();
        }
        for (std::size_t k = 0; k < 3; ++k)
            cols.v[k] = particles.v()[k].data();
        return cols;
    }

    // a staging buffer's (SoAArray: AoS particles staged, pushed, written back)
    template<std::size_t dim, std::size_t N>
    MKN_KUL_FN_SIG_RET auto columns(SoAArray<dim, N>& staged)
    {
        Columns<dim> cols;
        cols.w = staged.weight_.data();
        for (std::size_t k = 0; k < dim; ++k)
        {
            cols.c[k] = staged.iCell_[k].data();
            cols.d[k] = staged.delta_[k].data();
        }
        for (std::size_t k = 0; k < 3; ++k)
            cols.v[k] = staged.v_[k].data();
        return cols;
    }

    // staged slot i as a particle (the deposit of a staged copy)
    template<std::size_t dim, std::size_t N>
    MKN_KUL_FN_SIG_RET auto particle_at(SoAArray<dim, N> const& staged, std::size_t const i)
    {
        Particle<dim> p;
        p.weight() = staged.weight_[i];
        for (std::size_t k = 0; k < dim; ++k)
        {
            p.iCell()[k] = staged.iCell_[k][i];
            p.delta()[k] = staged.delta_[k][i];
        }
        for (std::size_t k = 0; k < 3; ++k)
            p.v()[k] = staged.v_[k][i];
        return p;
    }

    // per cell deposit (COPY, sorted slots, order 1): the lanes ending the push in the cell
    //  (CellDepositV), when the cell is in the non level ghost box
    template<std::size_t dim, typename Lanes>
    struct Window : public CellDepositV<dim, Lanes>
    {
        bool deposits = false;
    };

    // the push of one block of L slots on mkn::avx lanes:
    // doc/core/numerics/particles_synchronised_mover/moving/
    //  particles_moving.md; slots past n and gaps load weight 0: never live, their memory untouched
    template<auto type, MultiBorisMode mode, typename Interpolator_t, typename Lanes, bool record,
             typename EM, typename Layout, typename Boxing, typename Halfdt, typename RhoP,
             typename Flux>
    struct Push
    {
        static constexpr auto dim       = Layout::dimension;
        static constexpr std::size_t L  = Lanes::L;
        using Vd                        = Lanes::V;
        using Mk                        = Lanes::M;
        using Particle_t                = Particle<dim>;
        using Window_t                  = Window<dim, Lanes>;
        static constexpr bool copy      = mode == MultiBorisMode::COPY;
        static constexpr bool int_lanes = Lanes::int_lanes;

        EM const& em;
        Layout const& layout;
        Boxing const& boxing;
        Halfdt const& halfdt;
        double coef1;
        RhoP& rhoP;
        Flux& flux;
        mutable Interpolator_t interp{}; // m2p / p2m per lane: made once, not per block

        // one block of L slots from i0 (n of them real); everything it works on is its own (lane
        //  state, constants, the columns' pointers): it can stay in registers. Inlined into each
        //  call site: g and win known there (null or not), else gcc keeps one copy testing them
        //  (~9% slower on the coupled case)
        //  cell: the block's chunk's (the lanes' start without cell columns); on_crossed(slot,
        //  from, to) per live lane changing cell (record)
        template<bool cells, ParticleSpec spec>
        [[gnu::always_inline]] void
        operator()(Columns<dim, cells, spec> const& cols, std::size_t const i0, std::size_t const n,
                   auto const* g, auto const& cell, Window_t* win, auto&& on_crossed) const
        {
            // a column of cells as lanes: int32 lanes for a full block (a partial one could read
            //  past the array), else per lane
            auto const load_cells
                = [](int const* const p, std::size_t const n)
                      DAMN_LAMBDA_ALWAYS_INLINE { return Lanes::load_cells(p, n); };
            auto const store_cells = [](int* const p, Vd const& c)
                                         DAMN_LAMBDA_ALWAYS_INLINE { Lanes::store_cells(p, c); };
            auto const bc = [](double const x) DAMN_LAMBDA_ALWAYS_INLINE { return Lanes::bc(x); };
            auto const store
                = [](double* p, Vd const& v) DAMN_LAMBDA_ALWAYS_INLINE { Lanes::store(p, v); };
            auto const not_ = [](Mk const& m) DAMN_LAMBDA_ALWAYS_INLINE { return Lanes::not_(m); };

            // the columns' pointers and the constants as locals: through cols or this they would be
            //  reloaded after every store (they might alias)
            double* const Wp = cols.w;
            component_t<spec.delta>* Dp[dim];
            int* Cp[dim];
            component_t<spec.v>* Vp[3];
            for (std::size_t k = 0; k < dim; ++k)
            {
                Dp[k] = cols.d[k];
                Cp[k] = cols.c[k];
            }
            for (std::size_t k = 0; k < 3; ++k)
                Vp[k] = cols.v[k];
            double const coef1 = this->coef1;
            auto const& em     = this->em;
            auto const& layout = this->layout;
            auto const& boxing = this->boxing;
            auto const& halfdt = this->halfdt;
            auto& rhoP         = this->rhoP;
            auto& flux         = this->flux;
            auto& interp       = this->interp;

            Vd const limit = bc(static_cast<double>(particle_half_push_limit));
            Vd h[dim];
            for (std::size_t k = 0; k < dim; ++k)
                h[k] = bc(halfdt[k]);
            Vd lane_idx;
            {
                double t[L];
                for (std::size_t l = 0; l < L; ++l)
                    t[l] = static_cast<double>(l);
                lane_idx = Lanes::load(t);
            }
            Mk const none_m = Lanes::lt(bc(1.), bc(0.));

            Vd w, d[dim], c[dim], v[3], E[3], B[3];

            // boris::advance on the lanes; a lane of m over the limit throws its exception
            auto const advance = [&](Mk const& m) DAMN_LAMBDA_ALWAYS_INLINE {
                for (std::size_t k = 0; k < dim; ++k)
                {
                    Vd const f = boris::advance(d[k], v[k], h[k]);
                    Vd const x = f + d[k]; // delta + h v, exactly
                    if (Lanes::any(m & Lanes::gt(Lanes::abs(x), limit))) [[unlikely]]
                    {
                        double xs[L], vs[L], ms[L];
                        store(xs, x);
                        store(vs, v[k]);
                        store(ms, Lanes::select(m, bc(1.), bc(0.)));
                        for (std::size_t l = 0; l < L; ++l)
                            if (ms[l] > .5 and std::abs(xs[l]) > particle_half_push_limit)
                                mkn::kul::throw_exception<boris::MoveTwoCellException>(xs[l],
                                                                                       vs[l]);
                    }
                    c[k] = f + c[k];
                }
            };

            // the lanes as Particles, for the per lane m2p and deposit
            auto const lane_particles = [&](std::array<Particle_t, L>& ps) {
                double t[L];
                store(t, w);
                for (std::size_t l = 0; l < L; ++l)
                    ps[l].weight() = t[l];
                for (std::size_t k = 0; k < dim; ++k)
                {
                    store(t, c[k]);
                    for (std::size_t l = 0; l < L; ++l)
                        ps[l].iCell()[k] = static_cast<int>(t[l]);
                    store(t, d[k]);
                    for (std::size_t l = 0; l < L; ++l)
                        ps[l].delta()[k] = t[l];
                }
                for (std::size_t k = 0; k < 3; ++k)
                {
                    store(t, v[k]);
                    for (std::size_t l = 0; l < L; ++l)
                        ps[l].v()[k] = t[l];
                }
            };

            Mk const first = Lanes::lt(lane_idx, bc(static_cast<double>(n)));
            // delta and v: doubles loaded as they are; other encodings decoded once into doubles
            //  (the first n), encoded once back into the live lanes
            auto const load_real = [&](auto const* const p) DAMN_LAMBDA_ALWAYS_INLINE {
                if constexpr (std::is_same_v<std::remove_cvref_t<decltype(*p)>, double>)
                    return Lanes::mask_load(first, p);
                else
                {
                    double t[L]{};
                    for (std::size_t l = 0; l < n; ++l)
                        t[l] = static_cast<double>(p[l]);
                    return Lanes::mask_load(first, t);
                }
            };
            auto const store_real // a delta kept in [0, 1) as stored (store_delta)
                = [&](Mk const& m, auto* const p, Vd const& x, bool const delta)
                      DAMN_LAMBDA_ALWAYS_INLINE {
                          if constexpr (std::is_same_v<std::remove_cvref_t<decltype(*p)>, double>)
                              Lanes::mask_store(m, p, x);
                          else
                          {
                              double t[L], ms[L];
                              store(t, x);
                              store(ms, Lanes::select(m, bc(1.), bc(0.)));
                              for (std::size_t l = 0; l < n; ++l)
                                  if (ms[l] > .5)
                                  {
                                      if (delta)
                                          store_delta(p[l], t[l]);
                                      else
                                          p[l] = t[l];
                                  }
                          }
                      };
            w = Lanes::mask_load(first, Wp + i0);
            for (std::size_t k = 0; k < dim; ++k)
            {
                d[k] = load_real(Dp[k] + i0);
                if constexpr (cells)
                    c[k] = load_cells(Cp[k] + i0, n);
                else
                    c[k] = bc(static_cast<double>(cell[k]));
            }
            for (std::size_t k = 0; k < 3; ++k)
                v[k] = load_real(Vp[k] + i0);

            Mk const live = Lanes::gt(w, bc(0.)); // past n and gaps: weight 0
            Vd c_loaded[dim];                     // REF domain: crossings recorded
            for (std::size_t k = 0; k < dim; ++k)
                c_loaded[k] = c[k];

            advance(live);

            // the lanes' tests on the lanes: of m, those with their cell in [lo, hi]
            auto const inside = [&](Mk m, auto const& lo, auto const& hi) {
                for (std::size_t k = 0; k < dim; ++k)
                    m = m
                        & not_(Lanes::lt(c[k], bc(static_cast<double>(lo[k])))
                               | Lanes::gt(c[k], bc(static_cast<double>(hi[k]))));
                return m;
            };
            Mk accel = live;
            if constexpr (type == ParticleType::LevelGhost)
                accel = inside(live, boxing.ghostBox.lower, boxing.ghostBox.upper);
            Mk const off = g ? accel & not_(inside(accel, cell, cell)) : accel;

            std::array<Particle_t, L> ps; // per lane fallbacks only
            if (g)
                g->gather(d, E, B);
            if (Lanes::any(off)) // m2p per lane for the lanes off the cell (or all, without g)
            {
                lane_particles(ps);
                double e[3][L], b[3][L], o[L];
                store(o, Lanes::select(off, bc(1.), bc(0.)));
                for (std::size_t k = 0; k < 3; ++k)
                {
                    store(e[k], E[k]);
                    store(b[k], B[k]);
                }
                for (std::size_t l = 0; l < L; ++l)
                    if (o[l] > .5)
                    {
                        auto const [pE, pB] = interp.m2p(ps[l], em, layout);
                        for (std::size_t k = 0; k < 3; ++k)
                        {
                            e[k][l] = pE[k];
                            b[k][l] = pB[k];
                        }
                    }
                for (std::size_t k = 0; k < 3; ++k)
                {
                    E[k] = Lanes::load(e[k]);
                    B[k] = Lanes::load(b[k]);
                }
            }

            { // the lanes not accelerated keep their velocity
                std::array<Vd, 3> va{v[0], v[1], v[2]};
                boris::accelerate(va, std::array<Vd, 3>{E[0], E[1], E[2]},
                                  std::array<Vd, 3>{B[0], B[1], B[2]}, bc(coef1));
                for (std::size_t k = 0; k < 3; ++k)
                    v[k] = Lanes::select(accel, va[k], v[k]);
            }

            { // second half step: the lanes not accelerated stay
                Vd d0[dim], c0[dim];
                for (std::size_t k = 0; k < dim; ++k)
                {
                    d0[k] = d[k];
                    c0[k] = c[k];
                }
                advance(accel);
                for (std::size_t k = 0; k < dim; ++k)
                {
                    d[k] = Lanes::select(accel, d[k], d0[k]);
                    c[k] = Lanes::select(accel, c[k], c0[k]);
                }
            }

            if constexpr (copy)
            {
                Mk const in_win = (win and win->deposits) ? inside(accel, cell, cell) : none_m;
                if (win and win->deposits)
                    win->add(in_win, w, d, v);
                Mk const rest = accel & not_(in_win); // deposited per lane, if in the box
                if (Lanes::any(rest))
                {
                    lane_particles(ps);
                    double r[L];
                    store(r, Lanes::select(rest, bc(1.), bc(0.)));
                    for (std::size_t l = 0; l < L; ++l)
                        if (r[l] > .5 and isIn(ps[l].iCell(), boxing.nonLevelGhostBox))
                            interp.particleToMesh(ps[l], rhoP, flux, layout);
                }
            }
            else
            {
                if constexpr (record)
                { // the live lanes whose cell changed
                    Mk crossed = none_m;
                    for (std::size_t k = 0; k < dim; ++k)
                        crossed
                            = crossed | Lanes::lt(c[k], c_loaded[k]) | Lanes::gt(c[k], c_loaded[k]);
                    crossed = crossed & live;
                    if (Lanes::any(crossed))
                    {
                        double x[L], from[dim][L], to[dim][L];
                        store(x, Lanes::select(crossed, bc(1.), bc(0.)));
                        for (std::size_t k = 0; k < dim; ++k)
                        {
                            store(from[k], c_loaded[k]);
                            store(to[k], c[k]);
                        }
                        for (std::size_t l = 0; l < L; ++l)
                            if (x[l] > .5)
                            {
                                std::array<int, dim> f, t;
                                for (std::size_t k = 0; k < dim; ++k)
                                {
                                    f[k] = static_cast<int>(from[k][l]);
                                    t[k] = static_cast<int>(to[k][l]);
                                }
                                on_crossed(i0 + l, f, t);
                            }
                    }
                }
                if constexpr (!cells)
                { // the cell is the chunk's: only the rest is stored
                    for (std::size_t k = 0; k < dim; ++k)
                        store_real(live, Dp[k] + i0, d[k], /*delta=*/true);
                    for (std::size_t k = 0; k < 3; ++k)
                        store_real(live, Vp[k] + i0, v[k], /*delta=*/false);
                    return;
                }
                // a full block of live lanes (a chunk's inside: nearly all) stores its cells as
                //  int32 lanes, else per lane (no masked int32 store)
                bool const all_live = int_lanes and n == L and !Lanes::any(not_(live));
                double lv[L];
                if (!all_live)
                    store(lv, Lanes::select(live, bc(1.), bc(0.)));
                for (std::size_t k = 0; k < dim; ++k)
                {
                    store_real(live, Dp[k] + i0, d[k], /*delta=*/true);
                    if (all_live)
                        store_cells(Cp[k] + i0, c[k]);
                    else
                    {
                        double t[L];
                        store(t, c[k]);
                        for (std::size_t l = 0; l < n; ++l)
                            if (lv[l] > .5)
                                Cp[k][i0 + l] = static_cast<int>(t[l]);
                    }
                }
                for (std::size_t k = 0; k < 3; ++k)
                    store_real(live, Vp[k] + i0, v[k], /*delta=*/false);
            }
        }
    };

    template<auto type, MultiBorisMode mode, typename Interpolator_t, typename Lanes, bool record>
    MKN_KUL_FN_SIG_RET auto push(auto const& em, auto const& layout, auto const& boxing,
                                 auto const& halfdt, double const coef1, auto& rhoP, auto& flux)
    {
        return Push<type, mode, Interpolator_t, Lanes, record, std::decay_t<decltype(em)>,
                    std::decay_t<decltype(layout)>, std::decay_t<decltype(boxing)>,
                    std::decay_t<decltype(halfdt)>, std::decay_t<decltype(rhoP)>,
                    std::decay_t<decltype(flux)>>{em, layout, boxing, halfdt, coef1, rhoP, flux};
    }
} // namespace boris::block

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_DETAIL_SOA_CHUNKED_MOVING_AVX_HPP
