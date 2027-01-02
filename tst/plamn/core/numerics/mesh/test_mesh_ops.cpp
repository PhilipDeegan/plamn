#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particle_iteration.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/data/particles/particles_layout.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"
#include "plamn/core/numerics/interpolator/cell_gather.hpp"
#include "plamn/core/numerics/interpolator/interpolating.hpp"
#include "plamn/core/numerics/interpolator/interpolator.hpp"
#include "plamn/core/numerics/mesh/gather.hpp"
#include "plamn/core/numerics/mesh/scatter.hpp"
#include "plamn/core/numerics/mesh/spec.hpp"
#include "plamn/core/numerics/mesh/stencil.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/core/data/electromag/test_electromag_fixtures.hpp"
#include "tst/plamn/core/data/grid/test_layout_fixtures.hpp"
#include "tst/plamn/core/data/tensorfield/test_tensorfield_fixtures.hpp"
#include "tst/plamn/core/data/vecfield/test_vecfield_fixtures.hpp"
#include "tst/plamn/core/numerics/mesh/reference_interpolator.hpp"

#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/math/fixed_fma.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

// the stencil walks against the interpolator's kernels before them (reference_interpolator.hpp),
// every dimension and order: m2p, the fused
//  density + flux deposit (the time loop's) and the per field one (the atomic kernels' order)

namespace plamn::core
{
template<std::size_t dim_, std::size_t order_>
struct Param
{
    auto static constexpr dim   = dim_;
    auto static constexpr order = order_;
};

template<typename P>
struct MeshOpsTest : public ::testing::Test
{
    auto static constexpr dim   = P::dim;
    auto static constexpr order = P::order;
    auto static constexpr opts  = SimOpts{.dimension = dim, .interp_order = order};
    using Types                 = PLAMN_Types<opts>::Hybrid;
    using Layout_t              = Types::Layout_t;
    using Grid_t                = Types::Grid_t;
    auto static constexpr vf    = TensorFieldOptions<Types>{};
    using EM_t                  = UsableElectromag<vf>;
    using VecField_t            = UsableVecField<vf>;
    using S                     = HybridQuantity::Scalar;
    using Stencil_t             = mesh::Stencil<dim, order>;

    std::uint32_t static constexpr cells = 10;
    TestLayout<Layout_t> const layout{cells};
    std::mt19937_64 gen{1234};

    double uniform(double const lo, double const hi)
    {
        return std::uniform_real_distribution<double>{lo, hi}(gen);
    }

    std::vector<Particle<dim>> particles(std::size_t const n)
    {
        std::vector<Particle<dim>> out;
        std::uniform_int_distribution<int> cell{0, static_cast<int>(cells) - 1};
        for (std::size_t i = 0; i < n; ++i)
        {
            std::array<int, dim> c;
            std::array<double, dim> d;
            for (std::size_t k = 0; k < dim; ++k)
            {
                c[k] = cell(gen);
                d[k] = uniform(0, 1);
            }
            if (i % 7 == 0)
                d[0] = .5; // the dual stencils' switch
            out.emplace_back(uniform(.1, 3), c, d,
                             std::array<double, 3>{uniform(-2, 2), uniform(-2, 2), uniform(-2, 2)});
        }
        return out;
    }

    void randomize(auto& field)
    {
        for (std::size_t i = 0; i < field.size(); ++i)
            field.data()[i] = uniform(-1, 1);
    }

    static void zero(auto& field)
    {
        for (std::size_t i = 0; i < field.size(); ++i)
            field.data()[i] = 0;
    }

    static bool bit_equal(auto const& a, auto const& b)
    {
        return a.size() == b.size()
               and std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
    }

    static double max_diff(auto const& a, auto const& b)
    {
        double out = 0;
        for (std::size_t i = 0; i < a.size(); ++i)
            out = std::max(out, std::abs(a.data()[i] - b.data()[i]));
        return out;
    }

    static double max_abs(auto const& a)
    {
        double out = 0;
        for (std::size_t i = 0; i < a.size(); ++i)
            out = std::max(out, std::abs(a.data()[i]));
        return out;
    }

    // a scaled tolerance: the largest value's ulps
    void near(auto const& a, auto const& b, std::string const& name) const
    {
        // std::max drops a NaN difference, the maximum would miss it
        for (std::size_t i = 0; i < a.size(); ++i)
            if (not std::isfinite(a.data()[i]) or not std::isfinite(b.data()[i]))
            {
                ADD_FAILURE() << name << " not finite at node " << i << ": " << a.data()[i]
                              << " vs " << b.data()[i];
                return;
            }
        EXPECT_LE(max_diff(a, b), 1e-14 * max_abs(a)) << name;
        std::cout << name << " max diff " << max_diff(a, b) << '\n';
    }

    template<typename Particles_t>
    Particles_t aos_particles(std::size_t const n)
    {
        Particles_t out;
        for (auto const& p : particles(n))
            out.emplace_back(p);
        return out;
    }

    // particles of layout mode, empty: chunked ones on the layout's box
    template<LayoutMode mode>
    auto empty_of() const
    {
        using Ps = Particles<ParticlesOptions{dim, mode}>;
        if constexpr (is_chunked(mode))
            return make_particles<Ps>(layout.cells, Layout_t::options.particle_ghost_width);
        else
            return Ps{};
    }

    // made into ps: chunked ones with gaps between their chunks (weight 0 slots)
    void fill(auto& ps, std::vector<Particle<dim>> const& made) const
    {
        using Ps = std::decay_t<decltype(ps)>;
        if constexpr (requires { ps.reserve_arrivals(); }) // no cells in the slots
        {
            for (auto const& p : made)
                ps.expect_arrival(p.iCell());
            ps.reserve_arrivals();
            for (auto const& p : made)
                ps.append_reserved(p);
        }
        else
            for (auto const& p : made)
                ps.push_back(p);
        if constexpr (is_chunked(Ps::layout_mode))
        {
            ps.set_slack(.5, layout.cells);
            ps.sort();
        }
    }

    auto to_local() const
    {
        return [this](auto const& p) { return damn::core::to_local(layout, p); };
    }
    // as the interpolator's deposit: the ghost box's lower corner
    auto box_local() const
    {
        auto const box = damn::core::grow(layout.cells, Layout_t::options.field_ghost_width);
        return [box](auto const& p) { return p - box.lower; };
    }
};

using Params_t = testing::Types<Param<1, 1>, Param<1, 2>, Param<1, 3>, Param<2, 1>, Param<2, 2>,
                                Param<2, 3>, Param<3, 1>, Param<3, 2>, Param<3, 3>>;
TYPED_TEST_SUITE(MeshOpsTest, Params_t, );


// the interpolator rounds as the compiler contracts it, the walks by one rule: close, not equal
TYPED_TEST(MeshOpsTest, gatherIsTheInterpolatorsM2p)
{
    using T  = TestFixture;
    using S  = T::S;
    auto dim = T::dim;
    typename T::EM_t em{this->layout, false};
    for (auto& c : em.E)
        this->randomize(c);
    for (auto& c : em.B)
        this->randomize(c);

    auto constexpr spec = mesh::spec(
        mesh::read<centering<T::dim>(S::Ex)>(), mesh::read<centering<T::dim>(S::Ey)>(),
        mesh::read<centering<T::dim>(S::Ez)>(), mesh::read<centering<T::dim>(S::Bx)>(),
        mesh::read<centering<T::dim>(S::By)>(), mesh::read<centering<T::dim>(S::Bz)>());

    ref::Interpolator<T::dim, T::order> interp;
    typename T::Stencil_t stencil;
    double max_diff = 0;
    for (auto const& p : this->particles(500))
    {
        auto const [E, B] = interp.m2p(p, em, this->layout);
        mesh::set<spec.centerings()>(stencil, this->to_local(), p);
        auto const got
            = mesh::gather(spec, stencil, em.E[0], em.E[1], em.E[2], em.B[0], em.B[1], em.B[2]);
        for (std::size_t c = 0; c < 3; ++c)
        {
            max_diff = std::max({max_diff, std::abs(got[c] - E[c]), std::abs(got[3 + c] - B[c])});
            // fields in [-1, 1], weights summing to 1: values of magnitude 1 at most
            EXPECT_NEAR(got[c], E[c], 1e-14) << "E" << c << " dim " << dim;
            EXPECT_NEAR(got[3 + c], B[c], 1e-14) << "B" << c << " dim " << dim;
        }
    }
    std::cout << "m2p max diff " << max_diff << '\n';
}


// the moments' deposits, fused, per component and the momentum tensor: the interpolator's walks
//  round by one rule (and, atomic, in the fused order: the weights' product by v), the reference
//  as the compiler contracts it, or the atomic kernels' (v w coef) W: ulps apart
TYPED_TEST(MeshOpsTest, depositsAreTheReferences)
{
    using T = TestFixture;
    using S = T::S;

    auto const run = [&]<bool atomic>() {
        typename T::Grid_t rho0{"rho0", this->layout, S::rho}, rho1{"rho1", this->layout, S::rho},
            rho2{"rho2", this->layout, S::rho};
        typename T::VecField_t F0{"F0", this->layout, HybridQuantity::Vector::V},
            F1{"F1", this->layout, HybridQuantity::Vector::V},
            F2{"F2", this->layout, HybridQuantity::Vector::V};
        for (auto* f : {&rho0, &rho1, &rho2})
            T::zero(*f);
        for (auto* F : {&F0, &F1, &F2})
            for (auto& c : *F)
                T::zero(c);
        ref::Interpolator<T::dim, T::order, atomic> reference;
        Interpolator<InterpolatorSpec{
            .dimension = T::dim, .interp_order = T::order, .atomic = atomic}>
            interp, per;
        auto const box
            = damn::core::grow(this->layout.cells, T::Layout_t::options.field_ghost_width);
        for (auto const& p : this->particles(2000))
        {
            double const coef = this->uniform(.2, 1);
            reference.particleToMesh(p, rho0, F0, this->layout, coef);
            interp.particleToMesh(p, rho1, F1, this->layout, coef);
            per.p2m_setup(p, box);
            per.template p2m_per_component<0>(p, rho2, coef);
            per.template p2m_per_component<1>(p, F2[0], coef);
            per.template p2m_per_component<2>(p, F2[1], coef);
            per.template p2m_per_component<3>(p, F2[2], coef);
        }
        auto const tag = std::string{atomic ? " atomic" : ""};
        this->near(rho0, rho1, "rho" + tag);
        EXPECT_TRUE(T::bit_equal(rho1, rho2)) << "rho per component" << tag;
        for (std::size_t c = 0; c < 3; ++c)
        {
            this->near(F0[c], F1[c], "F" + std::to_string(c) + tag);
            EXPECT_TRUE(T::bit_equal(F1[c], F2[c])) << "F" << c << " per component" << tag;
        }
    };
    run.template operator()<false>();
    run.template operator()<true>();
}

TYPED_TEST(MeshOpsTest, momentumTensorIsTheReferences)
{
    using T  = TestFixture;
    using TF = UsableTensorField<T::vf.with_rank(2)>;
    TF M0{"M0", this->layout, HybridQuantity::Tensor::M},
        M1{"M1", this->layout, HybridQuantity::Tensor::M};
    for (auto* M : {&M0, &M1})
        for (auto& c : *M)
            T::zero(c);
    auto const ps = this->template aos_particles<ParticlesAoS<T::dim>>(2000);
    ref::MomentumTensorInterpolator<T::dim, T::order>{}(ps, M0, this->layout, 1.7);
    MomentumTensorInterpolator<InterpolatorSpec{.dimension = T::dim, .interp_order = T::order}>{}(
        ps, M1, this->layout, 1.7);
    for (std::size_t c = 0; c < 6; ++c)
        this->near(M0[c], M1[c], "M" + std::to_string(c));
}


// the same particles in every untiled layout (MomentumTensorInterpolating: AoS4SoAChunked's gaps
//  skipped): the AoS deposit's tensor, the sums in another order
TYPED_TEST(MeshOpsTest, momentumTensorInEveryLayout)
{
    using T         = TestFixture;
    using TF        = UsableTensorField<T::vf.with_rank(2)>;
    auto const made = this->particles(2000);

    TF M0{"M0", this->layout, HybridQuantity::Tensor::M};
    for (auto& c : M0)
        T::zero(c);
    ParticlesAoS<T::dim> aos;
    for (auto const& p : made)
        aos.emplace_back(p);
    MomentumTensorInterpolator<InterpolatorSpec{.dimension = T::dim, .interp_order = T::order}>{}(
        aos, M0, this->layout, 1.7);

    auto const run = [&]<LayoutMode mode>(std::string const& name) {
        auto ps = this->template empty_of<mode>();
        this->fill(ps, made);
        std::size_t visited = 0; // the particles, not the gaps
        for_each_particle(ps, [&](auto const&) { ++visited; });
        EXPECT_EQ(visited, made.size()) << name;
        if constexpr (is_chunked(mode))
        {
            EXPECT_GT(ps.slots(), made.size()) << name << ": no gaps";
        }
        TF M1{"M1", this->layout, HybridQuantity::Tensor::M};
        for (auto& c : M1)
            T::zero(c);
        MomentumTensorInterpolating<T::dim, T::order>{}.particleToMesh(ps, M1, this->layout, 1.7);
        for (std::size_t c = 0; c < 6; ++c)
            this->near(M0[c], M1[c], name + " M" + std::to_string(c));
    };
    run.template operator()<LayoutMode::AoS>("AoS");
    run.template operator()<LayoutMode::SoA>("SoA");
    run.template operator()<LayoutMode::SoAChunked>("SoAChunked");
    run.template operator()<LayoutMode::AoS4SoAChunked>("AoS4SoAChunked");
}


// every node a particle reaches: its value before fused with the weight product (the last weight
//  the multiplier), or with the factor (the weights' product rounded): the rule, not the compiler's
TYPED_TEST(MeshOpsTest, scatterRoundsByOneRule)
{
    using T = TestFixture;
    using S = T::S;
#if !PLAMN_HAVE_FAST_FMA
    GTEST_SKIP() << "no FMA: plain products and sums";
#endif
    auto constexpr c  = centering<T::dim>(S::Bx); // mixed in 2D, 3D
    auto const weight = [](auto const& p, double const coef) { return p.weight() * coef; };
    auto const vx     = [](auto const& p) { return p.v()[0]; };
    auto constexpr sc = mesh::spec(mesh::deposit<c>(weight), mesh::deposit<c>(weight, vx));
    typename T::Grid_t f0{"f0", this->layout, S::Bx}, f1{"f1", this->layout, S::Bx};
    typename T::Stencil_t stencil;
    for (auto const& p : this->particles(50))
    {
        this->randomize(f0);
        this->randomize(f1);
        std::vector<double> const before0(f0.data(), f0.data() + f0.size());
        std::vector<double> const before1(f1.data(), f1.data() + f1.size());
        double const coef = this->uniform(.2, 1);
        mesh::set<decltype(sc)::centerings()>(stencil, this->to_local(), p);
        mesh::scatter(sc, stencil, p, coef, f0, f1);

        auto const& shape = f0.shape();
        std::array<std::size_t, T::dim> n{};
        for (std::size_t k = 0; k < std::pow(T::order + 1, T::dim); ++k)
        {
            for (std::size_t d = 0, r = k; d < T::dim; ++d, r /= T::order + 1)
                n[T::dim - 1 - d] = r % (T::order + 1);
            std::size_t at = 0;
            double w       = weight(p, coef);
            for (std::size_t d = 0; d < T::dim; ++d)
            {
                auto const s = c[d] == Centering::primal
                                   ? stencil.template start<Centering::primal>(d)
                                   : stencil.template start<Centering::dual>(d);
                at           = at * shape[d] + s + n[d];
                if (d + 1 < T::dim)
                    w *= c[d] == Centering::primal
                             ? stencil.template weight<Centering::primal>(d)[n[d]]
                             : stencil.template weight<Centering::dual>(d)[n[d]];
            }
            auto constexpr l  = T::dim - 1;
            double const last = c[l] == Centering::primal
                                    ? stencil.template weight<Centering::primal>(l)[n[l]]
                                    : stencil.template weight<Centering::dual>(l)[n[l]];
            EXPECT_EQ(f0.data()[at], std::fma(w, last, before0[at]));
            EXPECT_EQ(f1.data()[at], std::fma(w * last, p.v()[0], before1[at]));
        }
    }
}


// gather and scatter of one centering are transposes: sum_p w f(x_p) = sum_nodes S(w) f, for
//  every centering (primal, dual, mixed)
TYPED_TEST(MeshOpsTest, scatterIsTheTransposeOfGather)
{
    using T          = TestFixture;
    using S          = T::S;
    auto const check = [&]<auto qty>() {
        auto constexpr c = centering<T::dim>(qty);
        typename T::Grid_t f{"f", this->layout, qty}, s{"s", this->layout, qty};
        this->randomize(f);
        T::zero(s);
        auto constexpr g  = mesh::spec(mesh::read<c>());
        auto constexpr sc = mesh::spec(
            mesh::deposit<c>([](auto const& p, double const coef) { return p.weight() * coef; }));
        typename T::Stencil_t stencil;
        double particles_side = 0, nodes_side = 0, scale = 0;
        for (auto const& p : this->particles(300))
        {
            mesh::set<mesh::Centerings{true, true}>(stencil, this->to_local(), p);
            auto const [at] = mesh::gather(g, stencil, f);
            particles_side += p.weight() * at;
            scale += std::abs(p.weight() * at);
            mesh::scatter(sc, stencil, p, 1., s);
        }
        for (std::size_t i = 0; i < f.size(); ++i)
            nodes_side += s.data()[i] * f.data()[i];
        EXPECT_NEAR(particles_side, nodes_side, 1e-13 * scale);
    };
    check.template operator()<S::rho>();
    check.template operator()<S::Ex>();
    check.template operator()<S::Ey>();
    check.template operator()<S::Bz>();
}


// the time loop's gather of E (hybrid_specs::em, the primal weights averaged along E's dual
//  directions) is the transpose of averaging the moment nodes' flux to E's nodes: the work of E on
//  the particles, sum_p w v . E(x_p), is sum_edges E (F_j + F_j+1) / 2, F deposited with the
//  density's weights (hybrid_specs::moments). Particles in the particle ghost cells too, each
//  dual stencil branch (delta .5)
TYPED_TEST(MeshOpsTest, gatherOfEIsTheTransposeOfTheAveragedFlux)
{
    using T              = TestFixture;
    auto constexpr dim   = T::dim;
    auto constexpr pgw   = static_cast<int>(T::Layout_t::options.particle_ghost_width);
    using Interpolator_t = Interpolator<T::opts>;
    typename T::EM_t em{this->layout, false};
    for (auto& c : em.E)
        this->randomize(c);
    for (auto& c : em.B)
        this->randomize(c);
    typename T::Grid_t density{"density", this->layout, T::S::rho};
    typename T::VecField_t flux{"flux", this->layout, HybridQuantity::Vector::V};
    T::zero(density);
    for (auto& c : flux)
        T::zero(c);

    std::uniform_int_distribution<int> cell{-pgw, static_cast<int>(T::cells) - 1 + pgw};
    Interpolator_t interp;
    double particles_side = 0, scale = 0;
    for (std::size_t i = 0; i < 400; ++i)
    {
        std::array<int, dim> c;
        std::array<double, dim> d;
        for (std::size_t k = 0; k < dim; ++k)
        {
            c[k] = cell(this->gen);
            d[k] = i % 5 == 0 ? .5 : this->uniform(0, 1);
        }
        Particle<dim> const p{this->uniform(.1, 3), c, d,
                              std::array<double, 3>{this->uniform(-2, 2), this->uniform(-2, 2),
                                                    this->uniform(-2, 2)}};
        auto const [E, B] = interp.m2p(p, em, this->layout);
        for (std::size_t k = 0; k < 3; ++k)
        {
            particles_side += p.weight() * p.v()[k] * E[k];
            scale += std::abs(p.weight() * p.v()[k] * E[k]);
        }
        interp.particleToMesh(p, density, flux, this->layout);
    }

    double nodes_side = 0;
    for (std::size_t k = 0; k < 3; ++k)
    {
        auto const& Ek = em.E[k];
        auto const& Fk = flux[k];
        // E_k: dual along k (k < dim), on the moment nodes elsewhere
        damn::core::for_each_point(ghost_box(this->layout, Ek), [&](auto const& lcl) {
            double f = Fk(lcl);
            if (k < dim)
            {
                auto up = lcl;
                ++up[k];
                f = .5 * (f + Fk(up));
            }
            nodes_side += Ek(lcl) * f;
        });
    }
    EXPECT_GT(scale, 0.);
    EXPECT_NEAR(particles_side, nodes_side, 1e-13 * scale);
}


// the order 1 movers' per cell gathers (CellGather1, CellGatherV on plain lanes): m2p's values,
//  a cell's particles on the lanes
TYPED_TEST(MeshOpsTest, cellGatherIsM2p)
{
    using T = TestFixture;
    if constexpr (T::order == 1)
    {
        auto constexpr dim          = T::dim;
        std::size_t constexpr lanes = 4;
        using Interpolator_t        = Interpolator<T::opts>;
        using Lanes_t               = damn::core::lanes::Plain<lanes>;
        typename T::EM_t em{this->layout, false};
        for (auto& c : em.E)
            this->randomize(c);
        for (auto& c : em.B)
            this->randomize(c);
        Interpolator_t interp;
        std::uniform_int_distribution<int> cell{0, static_cast<int>(T::cells) - 1};
        double max_diff = 0;
        for (std::size_t trial = 0; trial < 50; ++trial)
        {
            damn::core::Point<int, dim> c;
            for (std::size_t k = 0; k < dim; ++k)
                c[k] = cell(this->gen);
            CellGather1<dim, lanes> g1;
            CellGatherV<dim, Lanes_t> gv;
            g1.load(em, this->layout, c);
            gv.load(em, this->layout, c);
            double d[dim][lanes];
            typename Lanes_t::V dv[dim];
            for (std::size_t k = 0; k < dim; ++k)
                for (std::size_t l = 0; l < lanes; ++l)
                    dv[k].v[l] = d[k][l] = l == 0 and trial % 3 == 0 ? .5 : this->uniform(0, 1);
            double E1[3][lanes], B1[3][lanes];
            typename Lanes_t::V EV[3], BV[3];
            g1.gather(d, E1, B1);
            gv.gather(dv, EV, BV);
            for (std::size_t l = 0; l < lanes; ++l)
            {
                std::array<int, dim> ic;
                std::array<double, dim> dl;
                for (std::size_t k = 0; k < dim; ++k)
                {
                    ic[k] = c[k];
                    dl[k] = d[k][l];
                }
                Particle<dim> const p{1., ic, dl, std::array<double, 3>{0, 0, 0}};
                auto const [E, B] = interp.m2p(p, em, this->layout);
                for (std::size_t q = 0; q < 3; ++q)
                {
                    max_diff = std::max(
                        {max_diff, std::abs(E1[q][l] - E[q]), std::abs(B1[q][l] - B[q])});
                    EXPECT_NEAR(E1[q][l], E[q], 1e-14) << "E" << q << " dim " << dim;
                    EXPECT_NEAR(B1[q][l], B[q], 1e-14) << "B" << q << " dim " << dim;
                    EXPECT_EQ(EV[q].v[l], E1[q][l]);
                    EXPECT_EQ(BV[q].v[l], B1[q][l]);
                }
            }
        }
        std::cout << "cell gather max diff " << max_diff << '\n';
    }
}

} // namespace plamn::core

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
