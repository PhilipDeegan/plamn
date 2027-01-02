#ifndef PLAMN_CORE_NUMERICS_INTERPOLATOR_INTERPOLATOR_HPP
#define PLAMN_CORE_NUMERICS_INTERPOLATOR_INTERPOLATOR_HPP

// the hybrid model's particle <-> mesh operations, as specs on the mesh ops: a stencil walked by a
//  gather or a scatter (doc/core/numerics/mesh_ops.md)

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
// an interpolator's: its dimension, its order, whether its deposits add atomically
struct InterpolatorSpec
{
    std::size_t dimension = 0, interp_order = 0;
    bool atomic = false;
};
} // namespace plamn::core

namespace plamn::core::detail
{
template<InterpolatorSpec interp_spec>
class Interpolator;
template<InterpolatorSpec interp_spec>
class MomentumTensorInterpolator;

// any spec's: its dimension and interp_order, its atomic if it has one
template<typename Spec>
constexpr InterpolatorSpec interpolator_spec(Spec const& spec)
    requires requires { spec.atomic; };
template<typename Spec>
constexpr InterpolatorSpec interpolator_spec(Spec const& spec);
} // namespace plamn::core::detail

namespace plamn::core
{
// spec: anything with dimension and interp_order (an InterpolatorSpec, a layout's options, ...),
//  atomic if its deposits add atomically; specs alike share one class
template<auto spec>
using Interpolator = detail::Interpolator<detail::interpolator_spec(spec)>;
// the momentum tensor's deposit: plain adds whatever spec's atomic
template<auto spec>
using MomentumTensorInterpolator = detail::MomentumTensorInterpolator<InterpolatorSpec{
    .dimension = spec.dimension, .interp_order = spec.interp_order}>;
} // namespace plamn::core

namespace plamn::core::detail
{
template<InterpolatorSpec interp_spec>
class Interpolator
{
public:
    auto static constexpr dimension    = interp_spec.dimension;
    auto static constexpr interp_order = interp_spec.interp_order;
    auto static constexpr atomic_ops   = interp_spec.atomic;
    static_assert(dimension <= 3 and dimension > 0 and interp_order >= 1 and interp_order <= 3);

    using Stencil_t = mesh::Stencil<dimension, interp_order>;
    using Sink_t    = mesh::FieldSink<atomic_ops>;

    // E and B at a particle
    auto m2p(auto const& particle, auto const& Em, auto const& layout) DAMN_ALL;

    void particleToMesh(auto const& particle, auto& particleDensity, auto& flux,
                        damn::core::Box<int, dimension> const amrBox, double coef = 1.) DAMN_ALL;
    template<typename Layout>
    void particleToMesh(auto const& particle, auto& particleDensity, auto& flux,
                        Layout const& layout, double coef = 1.) DAMN_ALL;

    void p2m_setup(auto const& particle, auto const& layout) DAMN_ALL;
    // as particleToMesh(particle, ..., amrBox), for one component at a time via p2m_per_component
    void p2m_setup(auto const& particle, damn::core::Box<int, dimension> const& amrBox) DAMN_ALL;
    template<std::uint8_t IDX>
    void p2m_per_component(auto const& particle, auto& feeld, double coef = 1.) DAMN_ALL;

    template<typename Particles, typename VecField, typename Layout, typename Field>
    void operator()(Particles const& particles, Field& particleDensity, VecField& flux,
                    Layout const& layout, double coef = 1.)
        requires(!std::is_arithmetic_v<Layout>);

    // the last particle's stencil, for kernels laying out their own sums
    MKN_KUL_FN_SIG_RET auto const& stencil() const DAMN_ALL;

protected:
    MKN_KUL_FN_SIG_RET static auto local_to(damn::core::Box<int, dimension> const& box) DAMN_ALL;
    MKN_KUL_FN_SIG_RET static auto local_to(auto const& layout) DAMN_ALL;

    Stencil_t stencil_;
};


template<InterpolatorSpec interp_spec>
class MomentumTensorInterpolator : public Interpolator<interp_spec>
{
public:
    template<typename ParticleRange>
    void operator()(ParticleRange&& particleRange, auto& momentumTensor, auto const& layout,
                    double mass = 1.);

    // one particle, any layout's (for_each_particle's)
    void deposit(auto const& particle, auto& momentumTensor, auto const& layout, double mass = 1.);
};

} // namespace plamn::core::detail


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

// E and B with the primal weights averaged along their dual directions (mesh::Weighing::averaged):
//  E's work on the particles is then that of Ohm's ion current, the moments' flux averaged to E's
//  nodes, and B read as Ohm's V x B reads it, so a uniform drift feels no force
//  (doc/core/numerics/ohm_energy.md)
template<std::size_t dim>
auto constexpr em = [] {
    using S = HybridQuantity::Scalar;
    return mesh::spec(mesh::read<mesh::averaged_on_dual(centering<dim>(S::Ex))>(),
                      mesh::read<mesh::averaged_on_dual(centering<dim>(S::Ey))>(),
                      mesh::read<mesh::averaged_on_dual(centering<dim>(S::Ez))>(),
                      mesh::read<mesh::averaged_on_dual(centering<dim>(S::Bx))>(),
                      mesh::read<mesh::averaged_on_dual(centering<dim>(S::By))>(),
                      mesh::read<mesh::averaged_on_dual(centering<dim>(S::Bz))>());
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


namespace plamn::core::detail
{
template<typename Spec>
constexpr InterpolatorSpec interpolator_spec(Spec const& spec)
    requires requires { spec.atomic; }
{
    return {.dimension    = static_cast<std::size_t>(spec.dimension),
            .interp_order = static_cast<std::size_t>(spec.interp_order),
            .atomic       = static_cast<bool>(spec.atomic)};
}
template<typename Spec>
constexpr InterpolatorSpec interpolator_spec(Spec const& spec)
{
    return {.dimension    = static_cast<std::size_t>(spec.dimension),
            .interp_order = static_cast<std::size_t>(spec.interp_order)};
}

template<InterpolatorSpec interp_spec>
DAMN_ALWAYS_INLINE auto Interpolator<interp_spec>::m2p(auto const& particle, auto const& Em,
                                                       auto const& layout) DAMN_ALL
{
    auto constexpr spec = hybrid_specs::em<dimension>;
    mesh::set<spec.centerings()>(stencil_, local_to(layout), particle);
    auto const& [Ex, Ey, Ez] = Em.E();
    auto const& [Bx, By, Bz] = Em.B();
    auto const v             = mesh::gather(spec, stencil_, Ex, Ey, Ez, Bx, By, Bz);
    return std::tuple<std::array<double, 3>, std::array<double, 3>>{{v[0], v[1], v[2]},
                                                                    {v[3], v[4], v[5]}};
}

template<InterpolatorSpec interp_spec>
DAMN_ALWAYS_INLINE void
Interpolator<interp_spec>::particleToMesh(auto const& particle, auto& particleDensity, auto& flux,
                                          damn::core::Box<int, dimension> const amrBox,
                                          double coef) DAMN_ALL
{
    auto constexpr spec = hybrid_specs::moments<dimension>;
    mesh::set<spec.centerings()>(stencil_, local_to(amrBox), particle);
    auto& [xFlux, yFlux, zFlux] = flux();
    mesh::scatter<Sink_t>(spec, stencil_, particle, coef, particleDensity, xFlux, yFlux, zFlux);
}

template<InterpolatorSpec interp_spec>
template<typename Layout>
DAMN_ALWAYS_INLINE void
Interpolator<interp_spec>::particleToMesh(auto const& particle, auto& particleDensity, auto& flux,
                                          Layout const& layout, double coef) DAMN_ALL
{
    particleToMesh(particle, particleDensity, flux,
                   damn::core::grow(layout.cells, Layout::options.field_ghost_width), coef);
}

template<InterpolatorSpec interp_spec>
void Interpolator<interp_spec>::p2m_setup(auto const& particle, auto const& layout) DAMN_ALL
{
    mesh::set<mesh::Centerings{.primal = true}>(stencil_, local_to(layout), particle);
}
template<InterpolatorSpec interp_spec>
void Interpolator<interp_spec>::p2m_setup(auto const& particle,
                                          damn::core::Box<int, dimension> const& amrBox) DAMN_ALL
{
    mesh::set<mesh::Centerings{.primal = true}>(stencil_, local_to(amrBox), particle);
}

template<InterpolatorSpec interp_spec>
template<std::uint8_t IDX>
void Interpolator<interp_spec>::p2m_per_component(auto const& particle, auto& feeld,
                                                  double coef) DAMN_ALL
{
    static_assert(IDX < 4);
    mesh::scatter<Sink_t>(hybrid_specs::moment<dimension, IDX>, stencil_, particle, coef, feeld);
}

template<InterpolatorSpec interp_spec>
template<typename Particles, typename VecField, typename Layout, typename Field>
void Interpolator<interp_spec>::operator()(Particles const& particles, Field& particleDensity,
                                           VecField& flux, Layout const& layout, double coef)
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

template<InterpolatorSpec interp_spec>
auto const& Interpolator<interp_spec>::stencil() const DAMN_ALL
{
    return stencil_;
}

template<InterpolatorSpec interp_spec>
auto Interpolator<interp_spec>::local_to(damn::core::Box<int, dimension> const& box) DAMN_ALL
{
    return [lower = box.lower] DAMN_ALL(auto const& point) { return point - lower; };
}
template<InterpolatorSpec interp_spec>
auto Interpolator<interp_spec>::local_to(auto const& layout) DAMN_ALL
{
    return [&layout] DAMN_ALL(auto const& point) { return to_local(layout, point); };
}


template<InterpolatorSpec interp_spec>
template<typename ParticleRange>
void MomentumTensorInterpolator<interp_spec>::operator()(ParticleRange&& particleRange,
                                                         auto& momentumTensor, auto const& layout,
                                                         double mass)
{
    DAMN_LOG_START(3, "ParticleToMesh::operator()");
    for (auto const& particle : particleRange)
        deposit(particle, momentumTensor, layout, mass);
    DAMN_LOG_STOP(3, "ParticleToMesh::operator()");
}

template<InterpolatorSpec interp_spec>
void MomentumTensorInterpolator<interp_spec>::deposit(auto const& particle, auto& momentumTensor,
                                                      auto const& layout, double const mass)
{
    auto constexpr spec            = hybrid_specs::momentum_tensor<interp_spec.dimension>;
    auto& [xx, xy, xz, yy, yz, zz] = momentumTensor();
    mesh::set<spec.centerings()>(this->stencil_, this->local_to(layout), particle);
    mesh::scatter(spec, this->stencil_, particle, mass, xx, xy, xz, yy, yz, zz);
}

} // namespace plamn::core::detail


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
