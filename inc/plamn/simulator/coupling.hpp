#ifndef PLAMN_SIMULATOR_COUPLING_HPP
#define PLAMN_SIMULATOR_COUPLING_HPP

// what crosses the model boundary from an MHD level to the hybrid level over it:
// doc/simulator/coupling.md. One ion population for now: MHD's rho is that species' mass density

#include "plamn/core/data/grid/layout.hpp"
#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/data/ions/particle_initializers/maxwellian_particle_initializer.hpp"

#include "plamn/models/hybrid/sets.hpp"

#include "plamn/simulator/coupling_spec.hpp"

#include "damn/amr/level_map.hpp"
#include "damn/core/math/random.hpp"

#include "mkn/kul/random.hpp"
#include "mkn/kul/std/array.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::core
{
template<typename Type, std::size_t dim>
struct Box;
} // namespace damn::core
namespace plamn::models
{
template<auto opts>
struct HybridPatch;
template<auto opts>
struct MHDPatch;
} // namespace plamn::models

namespace plamn::simulator::coupling
{
template<typename>
inline constexpr bool is_mhd_patch_v = false;
template<auto opts>
inline constexpr bool is_mhd_patch_v<models::MHDPatch<opts>> = true;

// a level's patch data type is MHD's (LevelData holds patches by unique_ptr)
template<typename LevelData>
inline constexpr bool is_mhd_level_v
    = is_mhd_patch_v<std::decay_t<decltype(*std::declval<LevelData&>().data[0])>>;

// what the MHD level under a hybrid one holds a hybrid name as
inline std::string mhd_name(std::string const& hybrid)
{
    std::array<std::pair<std::string_view, std::string_view>, 4> constexpr prefixes{{
        {"EM_B_old_", "B_old_"}, // the old ones first: EM_B_ prefixes them too
        {"EM_E_old_", "E_old_"},
        {"EM_B_", "B_"},
        {"EM_E_", "E_"},
    }};
    for (auto const& [h, m] : prefixes)
        if (hybrid.starts_with(h))
            return std::string{m} + hybrid.substr(h.size());
    return hybrid;
}

inline std::vector<damn::amr::LevelPair> to_mhd_coarse(std::vector<damn::amr::LevelPair> pairs)
{
    for (auto& p : pairs)
    {
        p.coarse = mhd_name(p.coarse);
        if (!p.coarse_new.empty())
            p.coarse_new = mhd_name(p.coarse_new);
    }
    return pairs;
}

inline std::array<std::string, 5> const prim_names{"rho", "V_x", "V_y", "V_z", "P"};
inline std::string scratch_name(std::string const& prim)
{
    return "mhd_" + prim;
}

inline std::vector<damn::amr::LevelPair> const& prim_pairs()
{
    static auto const pairs = [] { // refined every step: built once (read only after)
        std::vector<damn::amr::LevelPair> out;
        out.reserve(prim_names.size());
        for (auto const& n : prim_names)
            out.push_back({n, scratch_name(n), ""});
        return out;
    }();
    return pairs;
}

// what a spawn's random streams are told apart by (spawn_seed): a coarse step's new level ghosts
//  by its end time's bits
struct Salt
{
    static constexpr std::uint64_t domain = 0, ghosts_at_init = 1;
    static std::uint64_t ghosts_new(double const t) { return std::bit_cast<std::uint64_t>(t); }
};

// the streams of a spawn: the population's seed (0x5eed if none), told apart from the
//  root loader's and from other spawns of the same cells by salt (e.g. a level ghost's coarse
//  step)
inline std::uint64_t spawn_seed(auto const& pop, std::uint64_t const salt)
{
    auto const& info = pop.particleInitializerInfo();
    std::optional<std::size_t> seed;
    if (info.contains("init") and info["init"].contains("seed"))
        seed = info["init"]["seed"].template to<std::optional<std::size_t>>();
    return damn::core::cell_key(seed ? *seed : std::size_t{0x5eed}, salt, 0, std::array<int, 1>{0});
}

// each population's particles (out(pop): which of its arrays) in cells (AMR boxes inside the
//  patch's scratch ghost box) from the MHD primitives on the patch's scratch grids; Te: the
//  isothermal electrons', level: the patch's level
template<auto opts>
void spawn(models::HybridPatch<opts>& patch,
           std::vector<damn::core::Box<int, opts.dimension>> const& cells, auto&& out,
           double const Te, std::uint64_t const salt)
{
    if (patch.populations.size() != 1)
        throw std::runtime_error("plamn coupling: one ion population for now");

    auto const& layout = patch.layout;
    auto const at      = [&](std::string const& prim, auto const& local) {
        auto const i = static_cast<std::size_t>(
            std::find(prim_names.begin(), prim_names.end(), prim) - prim_names.begin());
        return (*(*patch.over_mhd)[i])(local); // hybrid_coupling's (mhd_prim_names' order)
    };
    for (auto& pop : patch.ions)
    {
        auto const& info = pop.particleInitializerInfo();
        auto const nppc  = static_cast<std::uint32_t>(info["nbr_part_per_cell"].template to<int>());
        auto const cut_off = info.contains("density_cut_off")
                                 ? info["density_cut_off"].template to<double>()
                                 : 1e-16;
        auto const m = pop.mass(), q = pop.charge();
        auto const seed    = spawn_seed(pop, salt);
        auto const pop_key = mkn::kul::fnv1a64(pop.name());
        auto& particles    = out(pop);
        for (auto const& box : cells)
            core::for_each_amr_local(layout, box, [&](auto const& amr, auto const& local) {
                auto const n = at("rho", local) / m;
                if (!(n >= cut_off))
                    return;
                auto const Pi  = std::max(at("P", local) - Te * q * n, 0.);
                auto const vth = std::sqrt(Pi / (n * m));
                core::load_maxwellian_cell(
                    particles, amr.toArray(), n,
                    {at("V_x", local), at("V_y", local), at("V_z", local)}, {vth, vth, vth}, nppc,
                    damn::core::cell_key(seed, pop_key, layout.level, amr.toArray()));
            });
    }
}

// the mean at a point of centring `at` of values of centring `from` (value(p)): along a direction
//  where they differ its two neighbours, else the point. A primal point is its dual cell's
//  left face: a dual point i between primal i and i + 1
template<std::size_t dim>
MKN_KUL_FN_SIG_RET double stencil_mean(std::array<core::QtyCentering, dim> const& from,
                                       std::array<core::QtyCentering, dim> const& at,
                                       auto const& local, auto&& value)
{
    std::array<int, dim> first{}, count{};
    for (std::size_t d = 0; d < dim; ++d)
    {
        count[d] = from[d] == at[d] ? 1 : 2;
        first[d]
            = from[d] == core::QtyCentering::dual and at[d] == core::QtyCentering::primal ? -1 : 0;
    }
    double sum = 0;
    int n      = 0;
    std::array<int, dim> k{};
    while (true)
    {
        auto p = local;
        for (std::size_t d = 0; d < dim; ++d)
            p[d] += first[d] + k[d];
        sum += value(p);
        ++n;
        std::size_t d = 0;
        for (; d < dim and ++k[d] == count[d]; ++d)
            k[d] = 0;
        if (d == dim)
            break;
    }
    return sum / n;
}

template<typename Field>
MKN_KUL_FN_SIG_RET double mean_at(Field const& field, auto const& local,
                                  std::array<core::QtyCentering, Field::dimension> const& at)
{
    return stencil_mean(core::centering<Field::dimension>(field), at, local,
                        [&](auto const& p) { return field(p); });
}

// a field's mean over a cell (its centre's)
template<typename Field>
MKN_KUL_FN_SIG_RET double cell_mean(Field const& field, auto const& local)
{
    return mean_at(
        field, local,
        mkn::kul::ConstArray<core::QtyCentering, Field::dimension>(core::QtyCentering::dual));
}

// hybrid level patch's to_mhd (its domain cells) from its moments, momentum tensor (computed),
//  B and the isothermal electrons' Pe = Te n_e: the conserved state MHD holds, its pressure split
//  by spec.pressure
template<auto opts>
void sync_state(models::HybridPatch<opts>& patch, Spec const& spec, double const Te,
                double const gamma)
{
    auto& ions         = patch.ions;
    auto const& rho    = ions.massDensity();
    auto const& V      = ions.velocity();
    auto const& M      = ions.momentumTensor(); // xx xy xz yy yz zz
    auto const& B      = patch.em.B;
    auto const& n_e    = ions.chargeDensity();
    auto& out          = *patch.to_mhd; // rho, rhoV x y z, Etot
    auto const& layout = patch.layout;
    auto const cell
        = mkn::kul::ConstArray<core::QtyCentering, opts.dimension>(core::QtyCentering::dual);
    core::for_each_amr_local(layout, layout.cells, [&](auto const&, auto const& local) {
        double const r = cell_mean(rho, local);
        std::array<double, 3> rv{}, b{};
        for (std::size_t c = 0; c < 3; ++c)
        {
            // rho V at the nodes then meaned: the deposits' momentum, not the means' product
            rv[c] = stencil_mean(core::centering<opts.dimension>(rho), cell, local,
                                 [&](auto const& p) { return rho(p) * V[c](p); });
            b[c]  = cell_mean(B[c], local);
        }
        double const trM = cell_mean(M[0], local) + cell_mean(M[3], local) + cell_mean(M[5], local);
        double const bulk      = r > 0 ? (rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]) / r : 0.;
        double const Pe        = Te * cell_mean(n_e, local);
        double const B2        = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
        double const thermal_i = std::max(trM - bulk, 0.); // tr(M - rho V V) = 3 Pi
        double const ions_e
            = spec.pressure == Pressure::three_halves ? thermal_i / 2 : thermal_i / 3 / (gamma - 1);
        (*out[0])(local) = r;
        for (std::size_t c = 0; c < 3; ++c)
            (*out[1 + c])(local) = rv[c];
        (*out[4])(local) = bulk / 2 + ions_e + Pe / (gamma - 1) + B2 / 2;
    });
}

// {MHD level's, hybrid level's}: the state to_mhd holds, B
inline std::vector<damn::amr::LevelPair> const& sync_pairs()
{
    static auto const pairs = [] {
        std::vector<damn::amr::LevelPair> out{{"rho", "sync_rho", ""}, {"Etot", "sync_Etot", ""}};
        for (auto const c : {"x", "y", "z"})
        {
            out.push_back({std::string{"rhoV_"} + c, std::string{"sync_rhoV_"} + c, ""});
            out.push_back({std::string{"B_"} + c, std::string{"EM_B_"} + c, ""});
        }
        return out;
    }();
    return pairs;
}

// the hybrid level's fluxes along each direction, on its faces (all of the patch's: Area::level),
//  += coef times into patch's reflux_sums: from its moments, momentum tensor (computed), B, E and
//  the isothermal electrons' Pe = Te n_e (Ve = V), as MHD's fluxes of rho, rho V, Etot. The ions'
//  pressure by spec.pressure (tensor: the full one in the momentum and enthalpy fluxes), Pe in the
//  momentum flux by spec.momentum, no ion heat flux
template<auto opts>
void accumulate_reflux(models::HybridPatch<opts>& patch, Spec const& spec, double const Te,
                       double const gamma, double const coef)
{
    auto constexpr dim = opts.dimension;
    auto& ions         = patch.ions;
    auto const& rho    = ions.massDensity();
    auto const& V      = ions.velocity();
    auto const& M      = ions.momentumTensor(); // xx xy xz yy yz zz
    auto const& B      = patch.em.B;
    auto const& E      = patch.em.E;
    auto const& n_e    = ions.chargeDensity();
    auto const& layout = patch.layout;
    auto const nodes   = core::centering<dim>(rho);
    std::array<std::array<std::size_t, 3>, 3> constexpr ij{{{0, 1, 2}, {1, 3, 4}, {2, 4, 5}}};
    bool const tensor           = spec.pressure == Pressure::tensor;
    double const pe_in_momentum = spec.momentum == Momentum::with_pe ? 1. : 0.;

    for (std::size_t d = 0; d < dim; ++d)
    {
        auto& sums       = (*patch.reflux_sums)[d]; // rho, rho V x y z, Etot
        auto const faces = core::centering<dim>(*sums[0]);
        core::for_each_amr_local(
            layout, core::qty_box(layout.cells, faces), [&](auto const&, auto const& local) {
                auto const at  = [&](auto const& f) { return mean_at(f, local, faces); };
                double const r = at(rho);
                std::array<double, 3> rv{}, b{}, e{};
                std::array<double, 6> m{};
                for (std::size_t c = 0; c < 3; ++c)
                {
                    rv[c] = stencil_mean(nodes, faces, local,
                                         [&](auto const& p) { return rho(p) * V[c](p); });
                    b[c]  = at(B[c]);
                    e[c]  = at(E[c]);
                }
                for (std::size_t k = 0; k < 6; ++k)
                    m[k] = at(M[k]);
                std::array<double, 3> v{};
                for (std::size_t c = 0; c < 3; ++c)
                    v[c] = r > 0 ? rv[c] / r : 0.;
                // the thermal tensor, M - rho V V, and Pi its trace's third
                auto const thermal
                    = [&](std::size_t i, std::size_t j) { return m[ij[i][j]] - r * v[i] * v[j]; };
                double const trT = thermal(0, 0) + thermal(1, 1) + thermal(2, 2);
                double const Pi  = trT / 3;
                double const Pe  = Te * at(n_e);
                double const B2  = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
                double const v2  = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];

                auto const add = [&](std::size_t const k, double const flux) {
                    (*sums[k])(local) += coef * flux;
                };
                add(0, rv[d]);
                for (std::size_t c = 0; c < 3; ++c)
                {
                    double const ions_p = tensor ? thermal(d, c) : (c == d ? Pi : 0.);
                    double const iso    = c == d ? pe_in_momentum * Pe + B2 / 2 : 0.;
                    add(1 + c, r * v[d] * v[c] + ions_p + iso - b[d] * b[c]);
                }
                // energy: the ions' bulk and thermal energy carried, their pressure's work, the
                //  electrons' enthalpy, Poynting's E x B
                double const ions_e
                    = spec.pressure == Pressure::three_halves ? trT / 2 : Pi / (gamma - 1);
                double work = 0;
                for (std::size_t j = 0; j < 3; ++j)
                    work += (tensor ? thermal(d, j) : (j == d ? Pi : 0.)) * v[j];
                std::size_t const d1 = (d + 1) % 3, d2 = (d + 2) % 3;
                double const poynting = e[d1] * b[d2] - e[d2] * b[d1];
                add(4, (r * v2 / 2 + ions_e) * v[d] + work + gamma / (gamma - 1) * Pe * v[d]
                           + poynting);
            });
    }
}

// {MHD level's step fluxes, hybrid level's sums} along each direction: by spec.energy, Etot's
MKN_KUL_FN_SIG_RET inline std::vector<damn::amr::LevelPair> reflux_pairs(std::size_t const dim,
                                                                         Spec const& spec)
{
    std::vector<damn::amr::LevelPair> out;
    for (std::size_t d = 0; d < dim; ++d)
    {
        std::string const x{"xyz"[d]};
        auto const names = models::hybrid::mhd_reflux_names(d);
        out.push_back({"F_rho_butcher_" + x, names[0], ""});
        for (std::size_t c = 0; c < 3; ++c)
            out.push_back({"F_rhoV_butcher_" + x + "_" + "xyz"[c], names[1 + c], ""});
        if (spec.energy != Energy::none)
            out.push_back({"F_Etot_butcher_" + x, names[4], ""});
    }
    return out;
}

} // namespace plamn::simulator::coupling

#endif // PLAMN_SIMULATOR_COUPLING_HPP
