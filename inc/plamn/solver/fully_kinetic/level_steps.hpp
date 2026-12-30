#ifndef PLAMN_SOLVER_FULLY_KINETIC_LEVEL_STEPS_HPP
#define PLAMN_SOLVER_FULLY_KINETIC_LEVEL_STEPS_HPP

// the fully kinetic model's step on a level (doc/solver/fully_kinetic/advance.md): from B^n,
//  E^{n-1/2}, the particles' x^n and v^{n-1/2}
//   1. J^n (Esirkepov, x^n -+ v dt/2) and rho^{n-1/2}, summed over the patches' borders and
//      filtered (current_filter_passes)
//   2. Marder cleaning of E^{n-1/2} with rho^{n-1/2} (divergence_cleaning above 0)
//   3. E^{n+1/2} = E^{n-1/2} + dt c^2 (curl B^n - J^n) (Ampere-Maxwell)
//   4. B^{n+1/2} = B^n - dt/2 curl E^{n+1/2}
//   5. every species pushed (Boris) in E^{n+1/2}, B^{n+1/2}: x^{n+1}, v^{n+1/2}; the particles
//      that left their patch to the patch owning their cell
//   6. B^{n+1} = B^{n+1/2} - dt/2 curl E^{n+1/2}
//  each field's ghosts filled from the patches owning them after it changes; the per patch work
//  on damn's thread pools (FKLevel::per_patch_threaded). One level: no
//  coarser level to take level ghosts from, no finer one to synchronize with

#include "plamn/core/numerics/ampere_maxwell/ampere_maxwell.hpp"
#include "plamn/core/numerics/binomial_filter/binomial_filter.hpp"
#include "plamn/core/numerics/esirkepov/esirkepov.hpp"
#include "plamn/core/numerics/faraday/faraday_transformer.hpp"
#include "plamn/core/numerics/marder/marder.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"

#include "plamn/solver/fully_kinetic/level.hpp"
#include "plamn/solver/fully_kinetic/model.hpp"

#include "damn/amr/copy_dao.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cstddef>
#include <string>
#include <tuple>
#include <type_traits>

namespace plamn::solver::fully_kinetic
{
// the resources' keys of the step's exchanges (registered at setup: resource_keys)
struct Keys
{
    static constexpr char const* E      = "FK_EM_E";
    static constexpr char const* B      = "FK_EM_B";
    static constexpr char const* B_half = "FK_EM_B_half";
    static constexpr char const* J      = "FK_J";
    static constexpr char const* rho    = "FK_rho";
};

// the step from t to t + dt
template<auto opts>
void advance(FKModel<opts> const& model, FKLevel<opts> level, double t, double dt);

// E^{-1/2} from E^0 = 0, B^0 and the current of the particles' backward half segment, x^0 -
//  v dt/2 to x^0, filtered as the step's
template<auto opts>
void start_electric(FKModel<opts> const& model, FKLevel<opts> level, double dt);

} // namespace plamn::solver::fully_kinetic


namespace plamn::solver::fully_kinetic::detail
{
// a particle's AMR cell to its patch's local index (the first ghost node at 0)
template<typename Patch>
auto to_local(Patch const& patch)
{
    auto constexpr gw = static_cast<int>(Patch::Layout_t::options.field_ghost_width);
    return [lower = patch.layout.cells.lower, gw](auto const& amr) { return amr - lower + gw; };
}

void current_and_charge(auto& level, double dt, double back, double front);
void filter(auto& level, std::string const& key, int passes, auto&& fields_of);
void push(auto& level, double dt);

} // namespace plamn::solver::fully_kinetic::detail


namespace plamn::solver::fully_kinetic
{
template<typename Patch, typename Species>
struct SpeciesAccessor
{
    using Layout_t = Patch::Layout_t;
    struct Model_t
    {
        using particles_type  = Species::Particles_t;
        using electromag_type = Patch::Electromag_t;
    };
    struct View
    {
        std::string id;
        Layout_t layout;
        std::tuple<typename Species::Populations_t&, typename Patch::Electromag_t&> args;
        auto& patchID() const { return id; }
    };

    MKN_KUL_FN_SIG_RET std::size_t size() const { return 1; }
    View operator[](std::size_t const /*i*/)
    {
        return View{"", patch.layout, {species.populations, patch.em_half}};
    }
    MKN_KUL_FN_SIG_RET std::string id(std::size_t const /*i*/) const { return ""; }

    Patch& patch;
    Species& species;
};

template<auto opts>
void advance(FKModel<opts> const& model, FKLevel<opts> level, double const /*t*/, double const dt)
{
    auto const& in  = model.input;
    auto const c2   = in.c_over_va * in.c_over_va;
    auto const& lay = [](auto& patch) -> auto const& { return patch.layout; };

    detail::current_and_charge(level, dt, 1., 1.);
    detail::filter(level, Keys::J, in.current_filter_passes,
                   [](auto& patch) { return std::tie(patch.J[0], patch.J[1], patch.J[2]); });

    if (in.divergence_cleaning > 0)
    {
        detail::filter(level, Keys::rho, in.current_filter_passes,
                       [](auto& patch) { return std::tie(patch.rho); });
        level.per_patch_threaded([&](auto& patch) {
            auto const d = core::marder_coefficient(lay(patch), in.divergence_cleaning, dt);
            core::Marder{c2, d}(lay(patch), patch.em.E, patch.rho, dt);
        });
        level.fill_ghosts(Keys::E);
    }

    level.per_patch_threaded([&](auto& patch) {
        core::AmpereMaxwellTransformer{}(lay(patch), patch.em.B, patch.J, patch.em.E, dt, c2);
    });
    level.fill_ghosts(Keys::E);

    level.per_patch_threaded([&](auto& patch) {
        core::FaradayTransformer{}(lay(patch), patch.em.B, patch.em.E, patch.em_half.B, dt / 2);
    });
    level.fill_ghosts(Keys::B_half);

    detail::push(level, dt);

    level.per_patch_threaded([&](auto& patch) {
        core::FaradayTransformer{}(lay(patch), patch.em_half.B, patch.em.E, patch.em.B, dt / 2);
    });
    level.fill_ghosts(Keys::B);
}

template<auto opts>
void start_electric(FKModel<opts> const& model, FKLevel<opts> level, double const dt)
{
    auto const& in = model.input;
    auto const c2  = in.c_over_va * in.c_over_va;
    level.per_patch_threaded([](auto& patch) {
        for (auto& c : patch.em.E)
            c.zero();
    });
    detail::current_and_charge(level, dt, /*back=*/1., /*front=*/0.);
    detail::filter(level, Keys::J, in.current_filter_passes,
                   [](auto& patch) { return std::tie(patch.J[0], patch.J[1], patch.J[2]); });
    level.per_patch_threaded([&](auto& patch) {
        core::AmpereMaxwellTransformer{}(patch.layout, patch.em.B, patch.J, patch.em.E, -dt / 2,
                                         c2);
    });
    level.fill_ghosts(Keys::E);
}

} // namespace plamn::solver::fully_kinetic


namespace plamn::solver::fully_kinetic::detail
{
// J^n from x^n - back v dt/2 to x^n + front v dt/2, rho^{n-1/2} at x^n - v dt/2, every
//  species' domain particles; then the patches' ghost nodes' shares added to the patches owning
//  them
void current_and_charge(auto& level, double const dt, double const back, double const front)
{
    using Level_t = std::remove_cvref_t<decltype(level)>;
    core::Esirkepov<Level_t::dimension, Level_t::interp_order> const esirkepov;
    level.per_patch_threaded([&](auto& patch) {
        for (auto& c : patch.J)
            c.zero();
        patch.rho.zero();
        auto const local = to_local(patch);
        patch.for_each_species([&](auto& species) {
            for (auto& pop : species.populations)
            {
                esirkepov.current(pop.domainParticles(), patch.J, local, patch.layout.dx,
                                  pop.charge(), dt, back, front);
                esirkepov.charge(pop.domainParticles(), patch.rho, local, patch.layout.dx,
                                 pop.charge(), -dt / 2);
            }
        });
    });
    level.sum_borders(Keys::J);
    level.sum_borders(Keys::rho);
}

// passes of the binomial filter on each field fields_of(patch) gives, key's ghosts filled before
//  each (the filter reads one ghost layer) and after the last
void filter(auto& level, std::string const& key, int const passes, auto&& fields_of)
{
    level.fill_ghosts(key);
    for (int p = 0; p < passes; ++p)
    {
        level.per_patch_threaded([&](auto& patch) {
            std::apply([&](auto&... f) { (core::BinomialFilter{}(patch.layout, f), ...); },
                       fields_of(patch));
        });
        level.fill_ghosts(key);
    }
}

// every species of every patch pushed in em_half (E^{n+1/2}, B^{n+1/2}), its patch's boxing;
//  the particles leaving their patch (its patch ghosts) then copied to the patch owning their
//  cell, and dropped
void push(auto& level, double const dt)
{
    auto const each = [&](auto&& fn) {
        using Patch_t = std::remove_cvref_t<decltype(*level.data().data[0])>;
        if constexpr (Patch_t::Ions_t::per_patch_mover and Patch_t::Electrons_t::per_patch_mover)
            level.per_patch_threaded(fn);
        else
            level.per_patch(fn);
    };
    each([&](auto& patch) {
        using Patch_t = std::remove_cvref_t<decltype(patch)>;
        patch.for_each_species([&](auto& species) {
            using Species_t  = std::remove_cvref_t<decltype(species)>;
            using Accessor_t = SpeciesAccessor<Patch_t, Species_t>;
            Accessor_t accessor{patch, species};
            core::ParticlesSynchronisedMover<Species_t::mover_spec, Accessor_t> mover{accessor};
            mover.move(core::OnePatchBoxings{*species.boxing}, dt);
        });
    });
    auto const& routes = *level.model().particle_routes;
    level.copy(damn::amr::gather_leaving, routes.ions_leaving);
    level.copy(damn::amr::gather_leaving, routes.electrons_leaving);
    level.per_patch_threaded([](auto& patch) {
        patch.for_each_species([](auto& species) {
            for (auto& pop : species.populations)
                pop.patchGhostParticles().clear();
        });
    });
}

} // namespace plamn::solver::fully_kinetic::detail

#endif // PLAMN_SOLVER_FULLY_KINETIC_LEVEL_STEPS_HPP
