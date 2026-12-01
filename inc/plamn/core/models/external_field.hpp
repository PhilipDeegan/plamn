#ifndef PLAMN_CORE_MODELS_EXTERNAL_FIELD_HPP
#define PLAMN_CORE_MODELS_EXTERNAL_FIELD_HPP

// the input's external magnetic field (simulation/external_field): B0 = curl A0 from a vector
//  potential A0, a dipole's or the user's functions of space and time, and dB0/dt = curl dA0/dt
//  when they depend on time: doc/core/models/external_field.md

#include "plamn/initializer/data_provider.hpp"

#include "plamn/core/data/field/field.hpp"
#include "plamn/core/data/field/field_tiles.hpp"
#include "plamn/core/data/field/initializers/field_user_initializer.hpp"
#include "plamn/core/data/grid/layout.hpp"
#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/models/external_field_def.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"
#include "plamn/core/models/quantities/mhd_quantities.hpp"
#include "plamn/core/models/quantities/quantity.hpp"
#include "plamn/core/numerics/differential_operators.hpp"

#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/scratch.hpp"

#include "dict.hpp"
#include "mkn/kul/for.hpp"
#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>

namespace plamn::core
{
// whether the simulation node declares an external field, and one depending on time
MKN_KUL_FN_SIG_RET inline bool has_external_field(initializer::Dict const& sim)
{
    return sim.contains("external_field");
}
MKN_KUL_FN_SIG_RET inline bool external_field_depends_on_time(initializer::Dict const& sim)
{
    if (!has_external_field(sim))
        return false;
    auto const& ef = sim["external_field"];
    return static_cast<ExternalFieldType>(ef["type"].template to<int>())
               == ExternalFieldType::UserDefined
           and ef["is_time_dependent"].template to<bool>();
}

// a magnetic dipole at position, of moment (one component per direction), the field uniform
//  within radius of it (0: a point dipole). A0 = m x r / (4 pi |r|^3) in 3D, its z component
//  (m x r)_z / (2 pi |r|^2) in 2D (a line dipole), |r| taken at least radius
template<std::size_t dim>
struct Dipole
{
    Dipole(damn::core::Point<double, dim> const& position_, std::array<double, dim> const& moment_,
           double const radius)
        : position{position_}
        , moment{moment_}
        , radius2{radius * radius}
    {
        if (!std::isfinite(radius) or radius < 0. or !std::isfinite(radius2))
            throw std::invalid_argument("dipole radius must be finite and positive or zero, got "
                                        + std::to_string(radius));
    }

    // component c of A0 at x
    template<std::size_t c>
    MKN_KUL_FN_SIG_RET double potential(damn::core::Point<double, dim> const& x) const
    {
        std::array<double, 3> r{}, m{};
        double r2 = 0;
        for (std::size_t d = 0; d < dim; ++d)
        {
            r[d] = x[d] - position[d];
            m[d] = moment[d];
            r2 += r[d] * r[d];
        }
        r2 = std::max(r2, radius2);
        if (r2 == 0.)
            return 0.;
        auto constexpr j = (c + 1) % 3;
        auto constexpr k = (c + 2) % 3;
        double const mxr = m[j] * r[k] - m[k] * r[j];
        if constexpr (dim == 2)
            return c == 2 ? mxr / (2. * std::numbers::pi * r2) : 0.;
        else
            return mxr / (4. * std::numbers::pi * r2 * std::sqrt(r2));
    }

    damn::core::Point<double, dim> position;
    std::array<double, dim> moment;
    double radius2;
};

namespace detail
{
    // the E components of a field's quantity kind: A0's centering
    MKN_KUL_FN_SIG_RET constexpr auto e_components(HybridQuantity::Scalar)
    {
        return HybridQuantity::E();
    }
    MKN_KUL_FN_SIG_RET constexpr auto e_components(MHDQuantity::Scalar)
    {
        return MHDQuantity::E();
    }
} // namespace detail

template<std::size_t dim>
class ExternalField
{
public:
    using Functions = std::array<initializer::SpaceTimeFunction, 3>;

    // sim: the simulation node, with an external_field entry
    explicit ExternalField(initializer::Dict const& sim)
        : ExternalField{sim["external_field"], 0}
    {
    }

    MKN_KUL_FN_SIG_RET bool depends_on_time() const { return derivative_.has_value(); }

    // b0 = B0, and db0dt = dB0/dt when the field depends on time (else null), at t on their ghost
    //  boxes: vector field views on layout, tiled or not
    template<typename VecField, typename Layout>
    void operator()(VecField& b0, std::type_identity_t<VecField>* db0dt, Layout const& layout,
                    double const t) const
    {
        if constexpr (has_tiled_field_type_c<VecField>)
            for (std::size_t ti = 0; ti < tile_count(b0); ++ti)
            {
                auto b0_t = tile_at(b0, ti);
                if (db0dt)
                {
                    auto db0dt_t = tile_at(*db0dt, ti);
                    set_(b0_t, &db0dt_t, tile_layout(b0, ti), t);
                }
                else
                    set_(b0_t, static_cast<decltype(b0_t)*>(nullptr), tile_layout(b0, ti), t);
            }
        else
            set_(b0, db0dt, layout, t);
    }

private:
    ExternalField(initializer::Dict const& ef, int)
        : potential_{potential_of_(ef)}
    {
        if (ef.contains("is_time_dependent") and ef["is_time_dependent"].template to<bool>())
            derivative_ = functions_(ef, "potential_time_derivative");
    }

    static std::variant<Dipole<dim>, Functions> potential_of_(initializer::Dict const& ef)
    {
        if (!ef.contains("type"))
            throw std::runtime_error("external field requires a 'type'");
        switch (static_cast<ExternalFieldType>(ef["type"].template to<int>()))
        {
            case ExternalFieldType::Dipole:
                if constexpr (dim == 1)
                    throw std::runtime_error("a dipole in 1D makes no sense");
                else
                    return dipole_(ef);
            case ExternalFieldType::UserDefined: return functions_(ef, "potential");
        }
        throw std::runtime_error("external field: unknown type");
    }

    static Dipole<dim> dipole_(initializer::Dict const& ef)
        requires(dim > 1)
    {
        if (!ef.contains("radius")) // no default: 0 (a point dipole) must be explicit
            throw std::runtime_error("dipole external field requires a 'radius'");
        damn::core::Point<double, dim> position;
        std::array<double, dim> moment{};
        std::array<char const*, 3> constexpr xyz{"x", "y", "z"};
        for (std::size_t d = 0; d < dim; ++d)
        {
            position[d] = ef["position"][xyz[d]].template to<double>();
            moment[d]   = ef["moment"][xyz[d]].template to<double>();
        }
        return {position, moment, ef["radius"].template to<double>()};
    }

    static Functions functions_(initializer::Dict const& ef, std::string const& name)
    {
        auto const& node = ef[name];
        return {node["x"].template to<initializer::SpaceTimeFunction>(),
                node["y"].template to<initializer::SpaceTimeFunction>(),
                node["z"].template to<initializer::SpaceTimeFunction>()};
    }

    // A0 (or dA0/dt) at t on E's centering, over its ghost box: the user's functions
    template<typename A_t, typename Layout>
    static void fill_(std::array<A_t, 3>& A, Functions const& f, Layout const& layout,
                      double const t)
    {
        for (std::size_t c = 0; c < 3; ++c)
            FieldUserFunctionInitializer::initialize(A[c], layout,
                                                     [&](auto const& xyz) { return f[c](xyz, t); });
    }

    // a dipole's, at every node
    template<typename A_t, typename Layout>
    static void fill_(std::array<A_t, 3>& A, Dipole<dim> const& dipole, Layout const& layout,
                      double /*t*/)
    {
        mkn::kul::for_N<3>([&](auto ic) {
            constexpr std::size_t c = ic();
            auto& a                 = A[c];
            auto const qty          = a.physicalQuantity();
            auto const centering    = core::centering(layout, qty);
            damn::core::for_each_point(qty_ghost_box(layout, qty), [&](auto const& amr) {
                a(to_local(layout, amr))
                    = dipole.template potential<c>(coordinate(layout.dx, amr, centering));
            });
        });
    }

    // out = curl A over out's ghost box: each derivative of A along one of its primal directions
    //  lands on a dual node, one fewer than A has, so the stencil stays in A's ghost box
    template<typename Layout>
    static void curl_(auto& out, auto const& A, Layout const& layout)
    {
        auto const curlA = curl(layout, A);
        mkn::kul::for_N<3>([&](auto ic) {
            constexpr std::size_t c = ic();
            auto& o                 = out[c];
            damn::core::for_each_point(
                ghost_box(layout, o.physicalQuantity()),
                [&](auto const& ijk) { o(ijk) = curlA.template get<c>()(ijk); });
        });
    }

    // untiled views on layout (a patch's or a tile's); on the host (unified memory included).
    //  A0 over this thread's scratch: no allocation once warm
    template<typename V, typename Layout>
    void set_(V& b0, V* db0dt, Layout const& layout, double const t) const
    {
        auto constexpr qtys
            = detail::e_components(std::decay_t<decltype(b0[0].physicalQuantity())>{});
        using A_t = Field<dim, std::decay_t<decltype(qtys[0])>, double, damn::AllocatorMode::CPU>;

        std::array<std::array<std::uint32_t, dim>, 3> shapes{};
        std::array<std::size_t, 4> at{}; // each component's first value in the scratch
        for (std::size_t c = 0; c < 3; ++c)
        {
            shapes[c] = alloc_shape(layout, qtys[c]);
            at[c + 1] = at[c] + mkn::kul::math::product(shapes[c], std::size_t{1});
        }
        damn::core::Scratch<double> scratch{at[3]};
        std::array<A_t, 3> A{A_t{"A0_x", qtys[0], scratch.data() + at[0], shapes[0]},
                             A_t{"A0_y", qtys[1], scratch.data() + at[1], shapes[1]},
                             A_t{"A0_z", qtys[2], scratch.data() + at[2], shapes[2]}};

        std::visit([&](auto const& p) { fill_(A, p, layout, t); }, potential_);
        curl_(b0, A, layout);
        if (db0dt)
        {
            fill_(A, *derivative_, layout, t);
            curl_(*db0dt, A, layout);
        }
    }

    std::variant<Dipole<dim>, Functions> potential_;
    std::optional<Functions> derivative_;
};

} // namespace plamn::core

#endif // PLAMN_CORE_MODELS_EXTERNAL_FIELD_HPP
