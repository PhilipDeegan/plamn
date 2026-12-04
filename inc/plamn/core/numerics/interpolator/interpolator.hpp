#ifndef PLAMN_CORE_NUMERICS_INTERPOLATOR_INTERPOLATOR_HPP
#define PLAMN_CORE_NUMERICS_INTERPOLATOR_INTERPOLATOR_HPP

// the hybrid model's particle <-> mesh operations, as specs on the mesh ops: a stencil walked by a
//  gather or a scatter (doc/core/numerics/mesh_ops.md)

#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"
#include "plamn/core/models/quantities/quantity.hpp"
#include "plamn/core/numerics/mesh/gather.hpp"
#include "plamn/core/numerics/mesh/scatter.hpp"
#include "plamn/core/numerics/mesh/spec.hpp"
#include "plamn/core/numerics/mesh/stencil.hpp"

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/logger.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>

namespace plamn::core::mesh
{
template<bool atomic>
struct FieldSink;
} // namespace plamn::core::mesh

namespace plamn::core
{
template<std::size_t dim, std::size_t interpOrder, bool atomic_ops = false>
class Interpolator
{
    static_assert(dim <= 3 and dim > 0 and interpOrder >= 1 and interpOrder <= 3);

public:
    auto static constexpr interp_order = interpOrder;
    auto static constexpr dimension    = dim;

    using Stencil_t = mesh::Stencil<dim, interpOrder>;
    using Sink_t    = mesh::FieldSink<atomic_ops>;

    // E and B at a particle
    auto m2p(auto const& particle, auto const& Em, auto const& layout) DAMN_ALL;

    void particleToMesh(auto const& particle, auto& particleDensity, auto& flux,
                        damn::core::Box<int, dim> const amrBox, double coef = 1.) DAMN_ALL;
    template<typename Layout>
    void particleToMesh(auto const& particle, auto& particleDensity, auto& flux,
                        Layout const& layout, double coef = 1.) DAMN_ALL;

    void p2m_setup(auto const& particle, auto const& layout) DAMN_ALL;
    // as particleToMesh(particle, ..., amrBox), for one component at a time via p2m_per_component
    void p2m_setup(auto const& particle, damn::core::Box<int, dim> const& amrBox) DAMN_ALL;
    template<std::uint8_t IDX>
    void p2m_per_component(auto const& particle, auto& feeld, double coef = 1.) DAMN_ALL;

    template<typename Particles, typename VecField, typename Layout, typename Field>
    void operator()(Particles const& particles, Field& particleDensity, VecField& flux,
                    Layout const& layout, double coef = 1.)
        requires(!std::is_arithmetic_v<Layout>);

    // the last particle's stencil, for kernels laying out their own sums
    MKN_KUL_FN_SIG_RET auto const& stencil() const DAMN_ALL;

protected:
    MKN_KUL_FN_SIG_RET static auto local_to(damn::core::Box<int, dim> const& box) DAMN_ALL;
    MKN_KUL_FN_SIG_RET static auto local_to(auto const& layout) DAMN_ALL;

    Stencil_t stencil_;
};


template<std::size_t dim, std::size_t interpOrder, bool atomic_ops = false>
class MomentumTensorInterpolator : public Interpolator<dim, interpOrder, false>
{
public:
    template<typename ParticleRange>
    void operator()(ParticleRange&& particleRange, auto& momentumTensor, auto const& layout,
                    double mass = 1.);
};

} // namespace plamn::core


// the specs: what the hybrid model gathers and deposits
namespace plamn::core::hybrid_specs
{
// a particle's weight by the deposit's coefficient
struct Weight
{
    MKN_KUL_FN_SIG_RET double operator()(auto const& p, double const coef) const DAMN_ALL;
};

template<std::size_t c>
struct V
{
    MKN_KUL_FN_SIG_RET double operator()(auto const& p) const DAMN_ALL;
};

template<std::size_t i, std::size_t j>
struct VV
{
    MKN_KUL_FN_SIG_RET double operator()(auto const& p) const DAMN_ALL;
};

template<std::size_t dim>
auto constexpr primal = centering<dim>(HybridQuantity::Scalar::rho);

template<std::size_t dim>
auto constexpr em = [] {
    using S = HybridQuantity::Scalar;
    return mesh::spec(mesh::read<centering<dim>(S::Ex)>(), mesh::read<centering<dim>(S::Ey)>(),
                      mesh::read<centering<dim>(S::Ez)>(), mesh::read<centering<dim>(S::Bx)>(),
                      mesh::read<centering<dim>(S::By)>(), mesh::read<centering<dim>(S::Bz)>());
}();

// density and flux on the moment nodes, one walk
template<std::size_t dim>
auto constexpr moments
    = mesh::spec(mesh::deposit<primal<dim>>(Weight{}), mesh::deposit<primal<dim>>(Weight{}, V<0>{}),
                 mesh::deposit<primal<dim>>(Weight{}, V<1>{}),
                 mesh::deposit<primal<dim>>(Weight{}, V<2>{}));

// one of moments' fields: 0 the density, c the flux's component c - 1
template<std::size_t dim, std::size_t idx>
auto constexpr moment = mesh::spec(mesh::deposit<primal<dim>>(Weight{}, V<idx - 1>{}));
template<std::size_t dim>
auto constexpr moment<dim, 0> = mesh::spec(mesh::deposit<primal<dim>>(Weight{}));

// xx xy xz yy yz zz, coef the mass
template<std::size_t dim>
auto constexpr momentum_tensor = mesh::spec(mesh::deposit<primal<dim>>(Weight{}, VV<0, 0>{}),
                                            mesh::deposit<primal<dim>>(Weight{}, VV<0, 1>{}),
                                            mesh::deposit<primal<dim>>(Weight{}, VV<0, 2>{}),
                                            mesh::deposit<primal<dim>>(Weight{}, VV<1, 1>{}),
                                            mesh::deposit<primal<dim>>(Weight{}, VV<1, 2>{}),
                                            mesh::deposit<primal<dim>>(Weight{}, VV<2, 2>{}));
} // namespace plamn::core::hybrid_specs


namespace plamn::core
{
template<std::size_t dim, std::size_t interpOrder, bool atomic_ops>
DAMN_ALWAYS_INLINE auto Interpolator<dim, interpOrder, atomic_ops>::m2p(auto const& particle,
                                                                        auto const& Em,
                                                                        auto const& layout) DAMN_ALL
{
    auto constexpr spec = hybrid_specs::em<dim>;
    mesh::set<spec.centerings()>(stencil_, local_to(layout), particle);
    auto const& [Ex, Ey, Ez] = Em.E();
    auto const& [Bx, By, Bz] = Em.B();
    auto const v             = mesh::gather(spec, stencil_, Ex, Ey, Ez, Bx, By, Bz);
    return std::tuple<std::array<double, 3>, std::array<double, 3>>{{v[0], v[1], v[2]},
                                                                    {v[3], v[4], v[5]}};
}

template<std::size_t dim, std::size_t interpOrder, bool atomic_ops>
void Interpolator<dim, interpOrder, atomic_ops>::particleToMesh(
    auto const& particle, auto& particleDensity, auto& flux, damn::core::Box<int, dim> const amrBox,
    double coef) DAMN_ALL
{
    auto constexpr spec = hybrid_specs::moments<dim>;
    mesh::set<spec.centerings()>(stencil_, local_to(amrBox), particle);
    auto& [xFlux, yFlux, zFlux] = flux();
    mesh::scatter<Sink_t>(spec, stencil_, particle, coef, particleDensity, xFlux, yFlux, zFlux);
}

template<std::size_t dim, std::size_t interpOrder, bool atomic_ops>
template<typename Layout>
void Interpolator<dim, interpOrder, atomic_ops>::particleToMesh(auto const& particle,
                                                                auto& particleDensity, auto& flux,
                                                                Layout const& layout,
                                                                double coef) DAMN_ALL
{
    particleToMesh(particle, particleDensity, flux,
                   damn::core::grow(layout.cells, Layout::options.field_ghost_width), coef);
}

template<std::size_t dim, std::size_t interpOrder, bool atomic_ops>
void Interpolator<dim, interpOrder, atomic_ops>::p2m_setup(auto const& particle,
                                                           auto const& layout) DAMN_ALL
{
    mesh::set<mesh::Centerings{.primal = true}>(stencil_, local_to(layout), particle);
}
template<std::size_t dim, std::size_t interpOrder, bool atomic_ops>
void Interpolator<dim, interpOrder, atomic_ops>::p2m_setup(
    auto const& particle, damn::core::Box<int, dim> const& amrBox) DAMN_ALL
{
    mesh::set<mesh::Centerings{.primal = true}>(stencil_, local_to(amrBox), particle);
}

template<std::size_t dim, std::size_t interpOrder, bool atomic_ops>
template<std::uint8_t IDX>
void Interpolator<dim, interpOrder, atomic_ops>::p2m_per_component(auto const& particle,
                                                                   auto& feeld,
                                                                   double coef) DAMN_ALL
{
    static_assert(IDX < 4);
    mesh::scatter<Sink_t>(hybrid_specs::moment<dim, IDX>, stencil_, particle, coef, feeld);
}

template<std::size_t dim, std::size_t interpOrder, bool atomic_ops>
template<typename Particles, typename VecField, typename Layout, typename Field>
void Interpolator<dim, interpOrder, atomic_ops>::operator()(Particles const& particles,
                                                            Field& particleDensity, VecField& flux,
                                                            Layout const& layout, double coef)
    requires(!std::is_arithmetic_v<Layout>)
{
    DAMN_LOG_START(3, "ParticleToMesh::operator()");

    // SoA's iterators are thrust's zip iterators (thrust on the host too, see
    //  damn/core/def/detail/thrust.hpp)
    auto begin = particles.begin();
    auto end   = particles.end();

    for (auto currPart = begin; currPart != end; ++currPart)
        particleToMesh(*currPart, particleDensity, flux, layout, coef);

    DAMN_LOG_STOP(3, "ParticleToMesh::operator()");
}

template<std::size_t dim, std::size_t interpOrder, bool atomic_ops>
auto const& Interpolator<dim, interpOrder, atomic_ops>::stencil() const DAMN_ALL
{
    return stencil_;
}

template<std::size_t dim, std::size_t interpOrder, bool atomic_ops>
auto Interpolator<dim, interpOrder, atomic_ops>::local_to(
    damn::core::Box<int, dim> const& box) DAMN_ALL
{
    return [lower = box.lower] DAMN_ALL(auto const& point) { return point - lower; };
}
template<std::size_t dim, std::size_t interpOrder, bool atomic_ops>
auto Interpolator<dim, interpOrder, atomic_ops>::local_to(auto const& layout) DAMN_ALL
{
    return [&layout] DAMN_ALL(auto const& point) { return to_local(layout, point); };
}


template<std::size_t dim, std::size_t interpOrder, bool atomic_ops>
template<typename ParticleRange>
void MomentumTensorInterpolator<dim, interpOrder, atomic_ops>::operator()(
    ParticleRange&& particleRange, auto& momentumTensor, auto const& layout, double mass)
{
    auto constexpr spec            = hybrid_specs::momentum_tensor<dim>;
    auto& [xx, xy, xz, yy, yz, zz] = momentumTensor();

    DAMN_LOG_START(3, "ParticleToMesh::operator()");

    for (auto currPart = particleRange.begin(); currPart != particleRange.end(); ++currPart)
    {
        mesh::set<spec.centerings()>(this->stencil_, this->local_to(layout), *currPart);
        mesh::scatter(spec, this->stencil_, *currPart, mass, xx, xy, xz, yy, yz, zz);
    }
    DAMN_LOG_STOP(3, "ParticleToMesh::operator()");
}

} // namespace plamn::core


namespace plamn::core::hybrid_specs
{
DAMN_ALWAYS_INLINE double Weight::operator()(auto const& p, double const coef) const DAMN_ALL
{
    return p.weight() * coef;
}

template<std::size_t c>
DAMN_ALWAYS_INLINE double V<c>::operator()(auto const& p) const DAMN_ALL
{
    return p.v()[c];
}

template<std::size_t i, std::size_t j>
DAMN_ALWAYS_INLINE double VV<i, j>::operator()(auto const& p) const DAMN_ALL
{
    return p.v()[i] * p.v()[j];
}
} // namespace plamn::core::hybrid_specs

#endif
