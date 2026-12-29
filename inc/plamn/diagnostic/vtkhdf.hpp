#ifndef PLAMN_DIAGNOSTIC_VTKHDF_HPP
#define PLAMN_DIAGNOSTIC_VTKHDF_HPP

// pharevtkhdf diagnostics (the file: damn/hdf5/vtkhdf.hpp), and what both
// formats share: the declared diagnostics, their schedule: doc/diagnostic/vtkhdf.md

#include "plamn/core/models/quantities/quantity.hpp"

#include "plamn/amr/resources.hpp"

#include "plamn/diagnostic/quantities.hpp" // IWYU pragma: export

#include "plamn/input/diagnostics.hpp"

#include "damn/amr/field_resource.hpp"
#include "damn/amr/untiled.hpp"
#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/def.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/hdf5/vtkhdf.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace plamn::diagnostic
{
struct Diagnostic
{
    std::string type, quantity;
    std::vector<double> timestamps{};
    std::size_t flush_every = 1, next = 0, dumps = 0;
    // phareh5's /py_attrs: strings, but pyphare's heat_capacity_ratio (a double, as
    //  pyphare reads it)
    std::vector<std::pair<std::string, std::variant<std::string, double>>> attributes{};
};

// the input's diagnostics (input/diagnostics.hpp), each with its schedule's state
MKN_KUL_FN_SIG_RET inline std::vector<Diagnostic> diagnostics_from(input::Diagnostics const& in)
{
    std::vector<Diagnostic> out;
    for (auto const& d : in.list)
    {
        Diagnostic diag{.type        = std::string{mkn::kul::dao::names<
                            input::DiagnosticType>::of[static_cast<std::size_t>(d.type)]},
                        .quantity    = d.quantity,
                        .timestamps  = d.timestamps,
                        .flush_every = d.flush_every};
        for (auto const& [key, value] : d.attributes)
            diag.attributes.emplace_back(key, value);
        out.push_back(std::move(diag));
    }
    return out;
}

// due when a timestamp is within dt of t, compared as floats; the timestamps passed are caught up
MKN_KUL_FN_SIG_RET inline bool due(Diagnostic& diag, double const t, double const dt)
{
    bool is_due = false;
    while (diag.next < diag.timestamps.size()
           and static_cast<float>(diag.timestamps[diag.next] - t) < static_cast<float>(dt))
    {
        ++diag.next;
        is_due = true;
    }
    return is_due;
}

MKN_KUL_FN_SIG_RET inline std::string file_name(std::string const& quantity)
{
    auto name = quantity.substr(quantity.find_first_not_of('/'));
    std::replace(name.begin(), name.end(), '/', '_');
    return name + ".vtkhdf";
}

// a patch's field, its cells, where its rows go and which column it is
template<typename Field, typename Float>
struct PrimalInto
{
    Field const& field;
    damn::core::Box<int, Field::dimension> cells;
    std::span<Float> out;
    std::size_t n_components = 1, component = 0;
};

// on the primal nodes of the cells, x fastest, dual directions averaged (ghosts read); each value
//  at row * n_components + component, a 1D / 2D block repeated x_times (a 3D view)
template<std::uint32_t gw, typename Field, typename Float>
void primal_into_untiled_(PrimalInto<Field, Float> const& in)
{
    auto constexpr dim                                       = Field::dimension;
    auto const& [field, cells, out, n_components, component] = in;
    auto const resource   = damn::amr::field_resource<gw>(const_cast<Field&>(field));
    auto const centerings = damn::core::centering<dim>(field);

    // the primal nodes of the cells, x fastest
    damn::core::Box<int, dim> nodes = cells;
    for (std::size_t i = 0; i < dim; ++i)
        nodes.upper[i] += 1;
    auto const points = damn::hdf5::vtkhdf::points_of(cells);
    if (out.size() < damn::hdf5::vtkhdf::rows_of(cells) * n_components)
        throw std::runtime_error("plamn diagnostics: rows too small for the patch");

    std::array<int, dim> shape{};
    for (std::size_t i = 0; i < dim; ++i)
        shape[i] = nodes.upper[i] - nodes.lower[i] + 1;

    std::size_t n_dual = 0;
    for (std::size_t i = 0; i < dim; ++i)
        n_dual += centerings[i] == core::Centering::dual;
    double const weight = 1. / static_cast<double>(1u << n_dual);

    damn::core::for_each_point(nodes, [&](auto const& node) {
        // the node's row: Fortran order
        std::size_t row = 0;
        for (std::size_t i = dim; i-- > 0;)
            row = row * static_cast<std::size_t>(shape[i])
                  + static_cast<std::size_t>(node[i] - nodes.lower[i]);

        double v = 0;
        for (std::uint32_t corner = 0; corner < (1u << dim); ++corner)
        {
            damn::core::Point<int, dim> p = node;
            bool used                     = true;
            for (std::size_t i = 0; i < dim; ++i)
            {
                bool const high = corner >> i & 1u;
                if (centerings[i] == core::Centering::dual)
                    p[i] -= high ? 0 : 1; // the duals either side: cells node - 1 and node
                else if (high)
                    used = false; // primal: the node itself, once
            }
            if (used)
                v += value(resource, cells, p);
        }
        auto const f = static_cast<Float>(v * weight);
        for (std::size_t copy = 0; copy < damn::hdf5::vtkhdf::x_times<dim>; ++copy)
            out[(copy * points + row) * n_components + component] = f;
    });
}

// tiled fields from an untiled copy of their tiles
template<std::uint32_t gw, typename Field, typename Float>
void primal_into(PrimalInto<Field, Float> const& in)
{
    damn::amr::with_untiled(in.field, [&](auto const& f) {
        primal_into_untiled_<gw>(PrimalInto<std::decay_t<decltype(f)>, Float>{
            f, in.cells, in.out, in.n_components, in.component});
    });
}

// the same from PrimalInto's members as arguments
template<std::uint32_t gw, typename Field, typename Float>
void primal_into(Field const& field, damn::core::Box<int, Field::dimension> const& cells,
                 std::span<Float> const out, auto&&... args)
{
    primal_into<gw>(
        PrimalInto<Field, Float>{field, cells, out, std::forward<decltype(args)>(args)...});
}

} // namespace plamn::diagnostic

#endif // PLAMN_DIAGNOSTIC_VTKHDF_HPP
