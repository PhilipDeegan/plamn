#ifndef PLAMN_SIMULATOR_COUPLING_HPP
#define PLAMN_SIMULATOR_COUPLING_HPP

// what crosses the model boundary from an MHD level to the hybrid level over it:
// doc/simulator/coupling.md. One ion population for now: MHD's rho is that species' mass density

#include "plamn/core/data/grid/layout.hpp"
#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/data/ions/particle_initializers/maxwellian_particle_initializer.hpp"
#include "plamn/core/data/ions/particle_initializers/maxwellian_spec.hpp"
#include "plamn/core/models/quantities/quantity.hpp"

#include "plamn/models/hybrid/sets.hpp"

#include "plamn/simulator/coupling_spec.hpp"

#include "damn/amr/level_map.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/math/random.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/random.hpp"
#include "mkn/kul/std/array.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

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
        auto const draws   = core::maxwellian_draws_of(info);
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
                    particles,
                    core::MaxwellianCell{
                        amr.toArray(),
                        {n,
                         {at("V_x", local), at("V_y", local), at("V_z", local)},
                         {vth, vth, vth}},
                        nppc,
                        damn::core::cell_key(seed, pop_key, layout.level, amr.toArray())},
                    draws);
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

// a field's values by AMR index over a patch's cells (r: a field resource, tiled fields' leased
//  untiled temporaries)
template<typename Resource, typename Box>
struct At
{
    Resource r;
    Box cells;

    static constexpr std::size_t dimension = Box::dimension;

    double& operator()(auto const& p) const { return value(r, cells, p); }
    MKN_KUL_FN_SIG_RET auto centering() const { return core::centering<dimension>(*r.field); }
};

template<typename R, typename B>
MKN_KUL_FN_SIG_RET double mean_at(At<R, B> const& f, auto const& p,
                                  std::array<core::QtyCentering, B::dimension> const& at)
{
    return stencil_mean(f.centering(), at, p, f);
}

// a field's mean over a cell (its centre's)
template<typename R, typename B>
MKN_KUL_FN_SIG_RET double cell_mean(At<R, B> const& f, auto const& p)
{
    return mean_at(
        f, p, mkn::kul::ConstArray<core::QtyCentering, B::dimension>(core::QtyCentering::dual));
}

// a level's border (its cells' boxes, in its index space; its domain and which directions
//  are periodic): a point of a field is on it if the cells touching it (along its primal
//  directions, the two either side) are some in the level, some not
template<std::size_t dim>
struct LevelEdge
{
    using Box_t = damn::core::Box<int, dim>;
    std::vector<Box_t> cells;
    Box_t domain;
    std::array<bool, dim> periodic{};

    MKN_KUL_FN_SIG_RET bool inside(auto cell) const
    {
        for (std::size_t d = 0; d < dim; ++d)
            if (periodic[d])
            {
                int const n = domain.upper[d] - domain.lower[d] + 1;
                cell[d]     = domain.lower[d] + ((cell[d] - domain.lower[d]) % n + n) % n;
            }
        return std::ranges::any_of(cells, [&](auto const& b) { return damn::core::isIn(cell, b); });
    }

    MKN_KUL_FN_SIG_RET bool on(auto const& p,
                               std::array<core::QtyCentering, dim> const& centering) const
    {
        bool in = false, out = false;
        for (std::size_t corner = 0; corner < (std::size_t{1} << dim); ++corner)
        {
            auto cell = p;
            bool skip = false;
            for (std::size_t d = 0; d < dim; ++d)
                if (corner >> d & 1)
                {
                    if (centering[d] == core::QtyCentering::dual)
                        skip = true; // one cell along a dual direction
                    --cell[d];
                }
            if (skip)
                continue;
            (inside(cell) ? in : out) = true;
        }
        return in and out;
    }

    // box's points on the border, as unit boxes
    MKN_KUL_FN_SIG_RET std::vector<Box_t>
    points_on(Box_t const& box, std::array<core::QtyCentering, dim> const& centering) const
    {
        std::vector<Box_t> out;
        damn::core::for_each_point(box, [&](auto const& p) {
            if (on(p, centering))
                out.push_back(Box_t{p, p});
        });
        return out;
    }
};

// a refine operator op over its box but the level's border points (edge's): they are kept
template<typename Op, std::size_t dim>
struct ExceptOnEdge
{
    using Box_t = damn::core::Box<int, dim>;
    Op op;
    LevelEdge<dim> const* edge;
    int stencil = Op{}.stencil;

    template<typename R, typename Coarse>
        requires std::invocable<Op const&, R&, Box_t const&, Box_t const&, Coarse const&>
    void operator()(R& dst, Box_t const& cells, Box_t const& box, Coarse const& coarse) const
    {
        std::vector<Box_t> parts{box};
        for (auto const& p : edge->points_on(box, core::centering<dim>(*dst.field)))
        {
            std::vector<Box_t> rest;
            for (auto const& part : parts)
                for (auto const& r : part.remove(p))
                    rest.push_back(r);
            parts = std::move(rest);
        }
        for (auto const& part : parts)
            op(dst, cells, part, coarse);
    }
};

// what a feedback reads of a hybrid patch: its one population's density and flux (and mass), B,
//  E (the substep's average), the ions' charge density, the momentum tensor (computed: xx xy xz yy
//  yz zz)
template<typename F, typename T>
struct HybridFields
{
    double mass;
    F n;
    std::array<F, 3> flux, B, E;
    F n_e;
    std::array<T, 6> M;
};

// a hybrid patch's to_mhd fields (out: rho, rho V x y z, Etot) on its cells from its fields and
//  the isothermal electrons' Pe = Te n_e: the conserved state MHD holds, its pressure split by
//  spec.pressure
template<typename F, typename T>
void sync_state(HybridFields<F, T> const& f, auto const& out, auto const& cells, Spec const& spec,
                double const Te, double const gamma)
{
    damn::core::for_each_point(cells, [&](auto const& p) {
        double const r = f.mass * cell_mean(f.n, p);
        std::array<double, 3> rv{}, b{};
        for (std::size_t c = 0; c < 3; ++c)
        {
            rv[c] = f.mass * cell_mean(f.flux[c], p); // the deposits' momentum
            b[c]  = cell_mean(f.B[c], p);
        }
        double const trM       = cell_mean(f.M[0], p) + cell_mean(f.M[3], p) + cell_mean(f.M[5], p);
        double const bulk      = r > 0 ? (rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]) / r : 0.;
        double const Pe        = Te * cell_mean(f.n_e, p);
        double const B2        = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
        double const thermal_i = std::max(trM - bulk, 0.); // tr(M - rho V V) = 3 Pi
        double const ions_e
            = spec.pressure == Pressure::three_halves ? thermal_i / 2 : thermal_i / 3 / (gamma - 1);
        out[0](p) = r;
        for (std::size_t c = 0; c < 3; ++c)
            out[1 + c](p) = rv[c];
        out[4](p) = bulk / 2 + ions_e + Pe / (gamma - 1) + B2 / 2;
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

// a hybrid patch's fluxes along direction d on its faces there (edge: only those on the level's
//  border, Area::boundary; none: all, Area::level)
//  += coef times into sums (rho, rho V x y z, Etot), from its fields and the isothermal electrons'
//  Pe = Te n_e (Ve = V), as MHD's fluxes. The ions' pressure by spec.pressure (tensor: the full
//  one in the momentum and enthalpy fluxes), Pe in the momentum flux by spec.momentum, no ion heat
//  flux
template<typename F, typename T>
void accumulate_reflux(HybridFields<F, T> const& f, auto const& sums, std::size_t const d,
                       auto const& cells, Spec const& spec, double const Te, double const gamma,
                       double const coef, LevelEdge<F::dimension> const* const edge)
{
    std::array<std::array<std::size_t, 3>, 3> constexpr ij{{{0, 1, 2}, {1, 3, 4}, {2, 4, 5}}};
    bool const tensor           = spec.pressure == Pressure::tensor;
    double const pe_in_momentum = spec.momentum == Momentum::with_pe ? 1. : 0.;
    auto const faces            = sums[0].centering();
    damn::core::for_each_point(core::qty_box(cells, faces), [&](auto const& p) {
        if (edge and !edge->on(p, faces))
            return; // Area::boundary: the level's border only
        auto const at  = [&](auto const& g) { return mean_at(g, p, faces); };
        double const r = f.mass * at(f.n);
        std::array<double, 3> v{}, b{}, e{};
        std::array<double, 6> m{};
        for (std::size_t c = 0; c < 3; ++c)
        {
            v[c] = r > 0 ? f.mass * at(f.flux[c]) / r : 0.;
            b[c] = at(f.B[c]);
            e[c] = at(f.E[c]);
        }
        for (std::size_t k = 0; k < 6; ++k)
            m[k] = at(f.M[k]);
        // the thermal tensor, M - rho V V, and Pi its trace's third
        auto const thermal
            = [&](std::size_t i, std::size_t j) { return m[ij[i][j]] - r * v[i] * v[j]; };
        double const trT = thermal(0, 0) + thermal(1, 1) + thermal(2, 2);
        double const Pi  = trT / 3;
        double const Pe  = Te * at(f.n_e);
        double const B2  = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
        double const v2  = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        auto const add = [&](std::size_t const k, double const flux) { sums[k](p) += coef * flux; };
        add(0, r * v[d]);
        for (std::size_t c = 0; c < 3; ++c)
        {
            double const ions_p = tensor ? thermal(d, c) : (c == d ? Pi : 0.);
            double const iso    = c == d ? pe_in_momentum * Pe + B2 / 2 : 0.;
            add(1 + c, r * v[d] * v[c] + ions_p + iso - b[d] * b[c]);
        }
        // energy: the ions' bulk and thermal energy carried, their pressure's work, the
        //  electrons' enthalpy, Poynting's E x B
        double const ions_e = spec.pressure == Pressure::three_halves ? trT / 2 : Pi / (gamma - 1);
        double work         = 0;
        for (std::size_t j = 0; j < 3; ++j)
            work += (tensor ? thermal(d, j) : (j == d ? Pi : 0.)) * v[j];
        std::size_t const d1 = (d + 1) % 3, d2 = (d + 2) % 3;
        double const poynting = e[d1] * b[d2] - e[d2] * b[d1];
        add(4, (r * v2 / 2 + ions_e) * v[d] + work + gamma / (gamma - 1) * Pe * v[d] + poynting);
    });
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
