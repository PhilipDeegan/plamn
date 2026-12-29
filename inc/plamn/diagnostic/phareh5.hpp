#ifndef PLAMN_DIAGNOSTIC_PHAREH5_HPP
#define PLAMN_DIAGNOSTIC_PHAREH5_HPP

// phareh5 diagnostics, pyphare's default format, a file per quantity: the pieces; the file layout:
// doc/diagnostic/phareh5.md. A dump of one level only (fine_dump_lvl_max): its time holds that
// level only

#include "plamn/core/data/particles/particle_components.hpp"
#include "plamn/core/data/particles/particle_iteration.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/models/quantities/quantity.hpp"

#include "plamn/amr/resources.hpp"

#include "damn/amr/field_resource.hpp"
#include "damn/amr/untiled.hpp"
#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/def.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/point.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace damn::core
{
template<typename Type, std::size_t dim>
struct Box;
} // namespace damn::core

namespace plamn::diagnostic::phareh5
{
// the ghost widths phareh5 files hold, as pyphare's readers expect them, whatever plamn's own
//  widths
template<std::size_t interp>
std::uint32_t constexpr field_ghosts = std::array{2u, 4u, 4u}[interp - 1];
template<std::size_t interp>
std::uint32_t constexpr particle_ghosts = std::array{1u, 2u, 2u}[interp - 1];

// /ions/pop/protons/flux -> ions_pop_protons_flux.h5
MKN_KUL_FN_SIG_RET inline std::string file_name(std::string const& quantity)
{
    auto name = quantity.substr(quantity.find_first_not_of('/'));
    std::replace(name.begin(), name.end(), '/', '_');
    return name + ".h5";
}

// a time's key in phareh5 files, as pyphare's readers expect it: fixed, 10 decimals, every digit
//  kept
MKN_KUL_FN_SIG_RET inline std::string time_key(double const t)
{
    std::ostringstream out;
    out.precision(10);
    out << std::fixed << t;
    return out.str();
}

MKN_KUL_FN_SIG_RET inline std::string patch_path(std::string const& time, int const level,
                                                 int const rank, std::uint32_t const id)
{
    return "/t/" + time + "/pl" + std::to_string(level) + "/p" + std::to_string(rank) + "#"
           + std::to_string(id);
}

// a patch's field on the phareh5 ghost box (ghosts G of plamn's gw), C order (x slowest): its
//  shape, and its values into out
template<std::uint32_t gw, std::uint32_t G, typename Field, typename Float>
void field_values_untiled_(Field const& field, damn::core::Box<int, Field::dimension> const& cells,
                           std::vector<std::size_t>& shape, std::vector<Float>& out)
{
    static_assert(G <= gw, "plamn's field ghosts narrower than phareh5's");
    auto constexpr dim    = Field::dimension;
    auto const resource   = damn::amr::field_resource<gw>(const_cast<Field&>(field));
    auto const centerings = damn::core::centering<dim>(field);

    damn::core::Point<int, dim> lower;
    shape.assign(dim, 0);
    std::size_t n = 1;
    for (std::size_t i = 0; i < dim; ++i)
    {
        lower[i] = cells.lower[i] - static_cast<int>(G);
        shape[i] = static_cast<std::size_t>(cells.upper[i] - cells.lower[i] + 1)
                   + (centerings[i] == core::Centering::primal ? 1 : 0) + 2 * G;
        n *= shape[i];
    }
    out.resize(n);
    for (std::size_t k = 0; k < n; ++k)
    {
        damn::core::Point<int, dim> p;
        auto rest = k;
        for (std::size_t i = dim; i-- > 0;) // C order: the last direction fastest
        {
            p[i] = lower[i] + static_cast<int>(rest % shape[i]);
            rest /= shape[i];
        }
        out[k] = static_cast<Float>(value(resource, cells, p));
    }
}

// tiled fields from an untiled copy of their tiles
template<std::uint32_t gw, std::uint32_t G, typename Field, typename Float>
void field_values(Field const& field, damn::core::Box<int, Field::dimension> const& cells,
                  std::vector<std::size_t>& shape, std::vector<Float>& out)
{
    damn::amr::with_untiled(
        field, [&](auto const& f) { field_values_untiled_<gw, G>(f, cells, shape, out); });
}

// phareh5's particle datasets (pyphare's keys and shapes): weight (n, 1), iCell (n, dim),
//  delta (n, dim), v (n, 3), each row-major
template<std::size_t dim>
struct ParticleColumns
{
    std::size_t n = 0;
    std::vector<double> weight, delta, v;
    std::vector<int> iCell;
};

// particle by particle: tiled arrays, and chunked ones whose cell is their chunk's
MKN_KUL_FN_SIG_RET auto particle_columns(auto const& particles)
    requires(core::TiledParticles<decltype(particles)>
             or core::SlotCelledParticles_c<decltype(particles)>)
{
    auto constexpr dim = std::decay_t<decltype(particles)>::dimension;
    ParticleColumns<dim> out;
    core::for_each_particle(particles, [&](auto const& p) {
        out.weight.push_back(p.weight());
        for (std::size_t i = 0; i < dim; ++i)
        {
            out.iCell.push_back(p.iCell()[i]);
            out.delta.push_back(p.delta()[i]);
        }
        for (std::size_t i = 0; i < 3; ++i)
            out.v.push_back(p.v()[i]);
    });
    out.n = out.weight.size();
    return out;
}

MKN_KUL_FN_SIG_RET auto particle_columns(auto const& particles)
    requires(!core::TiledParticles<decltype(particles)>
             and !core::SlotCelledParticles_c<decltype(particles)>)
{
    auto constexpr dim = std::decay_t<decltype(particles)>::dimension;
    ParticleColumns<dim> out;
    if (particles.size() == 0)
        return out;
    auto const c = core::components(particles);
    out.weight.reserve(particles.size());
    out.iCell.reserve(particles.size() * dim);
    out.delta.reserve(particles.size() * dim);
    out.v.reserve(particles.size() * 3);
    for (std::size_t j = 0; j < particles.size(); ++j)
    {
        if (c.weight[j] == 0) // SoAChunked's gaps
            continue;
        out.weight.push_back(c.weight[j]);
        for (std::size_t i = 0; i < dim; ++i)
        {
            out.iCell.push_back(c.iCell[i][j]);
            out.delta.push_back(c.delta[i][j]);
        }
        for (std::size_t i = 0; i < 3; ++i)
            out.v.push_back(c.v[i][j]);
    }
    out.n = out.weight.size();
    return out;
}

} // namespace plamn::diagnostic::phareh5

#endif // PLAMN_DIAGNOSTIC_PHAREH5_HPP
