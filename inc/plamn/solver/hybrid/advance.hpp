#ifndef PLAMN_SOLVER_HYBRID_ADVANCE_HPP
#define PLAMN_SOLVER_HYBRID_ADVANCE_HPP

// a hybrid level's step, and the steps that initialize and regrid a level
//  reuses: doc/solver/hybrid/advance.md

#include "plamn/core/data/field/field_algorithm.hpp"
#include "plamn/core/data/field/level_fields.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/ampere/ampere_transformer.hpp"
#include "plamn/core/numerics/faraday/faraday_transformer.hpp"
#include "plamn/core/numerics/field_transform.hpp"
#include "plamn/core/numerics/ohm/ohm_transformer.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"

#include "plamn/models/hybrid/patch.hpp"
#include "plamn/models/level_transform.hpp"

#include "plamn/solver/hybrid/electron/closures.hpp"
#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/hybrid/moments.hpp"

#include "plamn/simulator/level_accessor.hpp"

#include "damn/amr/copy.hpp"
#include "damn/core/def.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"

#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <memory>
#include <ranges>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::solver::hybrid
{
void fill_ion_borders(auto&& level)
{
    // the first exchange after the push: waits here are other ranks' longer pushes
    DAMN_LOG_SCOPE(1, "Simulator::fill_ion_borders_");
    level.copy(damn::amr::sum_borders, "IonPopBorderSum");
}

namespace detail
{
    // J = curl B on every tile of the level, from its sets' layouts (models::level_transform:
    //  one launch on the device), per sets (one, but a regrid's patches made apart until settled)
    template<auto electromag, auto opts>
    void ampere_level(auto& level)
    {
        using Patch_t  = HybridModel<opts>::Patch_t;
        using Sets_t   = Patch_t::Sets_t;
        using Layouts  = std::vector<typename Patch_t::Layout_t const*>; // by slot
        using Vector_t = models::level_transform::Vector;
        std::vector<std::pair<Sets_t*, Layouts>> by_sets;
        std::string B;
        level.per_patch([&](auto& patch) {
            if (B.empty())
                B = patch.vector_field((patch.*electromag).B);
            auto* const sets = patch.binding_.sets.get();
            auto it = std::ranges::find(by_sets, sets, &std::pair<Sets_t*, Layouts>::first);
            if (it == by_sets.end())
                it = by_sets.insert(it, {sets, Layouts(sets->slots(), nullptr)});
            it->second[patch.binding_.index] = &patch.layout;
        });
        for (auto& [sets, layouts] : by_sets)
            models::level_transform::on_sets(
                core::AmpereTransformer{}, *sets,
                [&](std::size_t const slot) { return layouts[slot]; }, Vector_t{B}, Vector_t{"J"});
    }
    // the electrons' Ve per patch, one launch for the level on unified memory (their Pe: the
    //  model's closure, pressure_level)
    template<auto opts>
        requires(opts.alloc_mode == damn::AllocatorMode::GPU_UNIFIED
                 and !core::tiles_fields(opts.layout_mode))
    void electrons_level(auto& level)
    {
        auto const item_of
            = [](auto& patch) { return patch.electrons().make_velocity_item(patch.layout); };
        using Patch_t = HybridModel<opts>::Patch_t;
        using Item_t  = decltype(item_of(std::declval<Patch_t&>()));
        static thread_local damn::core::gpu::Vec_t<Item_t> items;
        items.clear();
        level.per_patch([&](auto& patch) { items.push_back(item_of(patch)); });
        std::decay_t<decltype(std::declval<Patch_t&>().electrons())>::run_velocity_gpu(items);
    }
    template<auto opts>
        requires(opts.alloc_mode == damn::AllocatorMode::CPU
                 or core::tiles_fields(opts.layout_mode))
    void electrons_level(auto& level)
    {
        level.per_patch_threaded([&](auto& patch) { patch.electrons().update(patch.layout); });
    }

    // Bnew = B - dt curl E on every patch of the level
    template<auto B_to, auto opts>
    void faraday_level(auto& level, auto const& E_of, double const dt)
    {
        core::field_transform::on_level<typename HybridModel<opts>::Patch_t>(
            core::FaradayTransformer{dt}, level,
            [&](auto& patch) { return std::tie(patch.em.B, E_of(patch), (patch.*B_to).B); });
    }

    // E from Ohm's law on every patch of the level
    template<auto electromag, auto opts>
    void ohm_level(HybridModel<opts> const& model, auto& level)
    {
        core::field_transform::on_level<typename HybridModel<opts>::Patch_t>(
            core::OhmTransformer{*model.ohm}, level, [](auto& patch) {
                auto& em = patch.*electromag;
                return std::tie(patch.electrons().density(), patch.electrons().velocity(),
                                patch.electrons().pressure(), em.B, patch.J, em.E);
            });
    }
} // namespace detail

// J from B (Ampere, on the physical box + 1: what Ohm reads, so J is never exchanged), the
// electrons from the ions and J, then E from Ohm's law; electromag: the HybridPatch member
// holding the B used and the E computed, the model's (em) or the predicted one (emPred)
template<auto electromag, auto opts>
void ampere_ohm(HybridModel<opts> const& model, auto&& level, ClosureStage const& stage = {})
{
    // one loop each, so each has its own scope (time, counters)
    {
        DAMN_LOG_SCOPE(1, "Simulator::ampere");
        detail::ampere_level<electromag, opts>(level);
    }
    {
        DAMN_LOG_SCOPE(1, "Simulator::electrons");
        detail::electrons_level<opts>(level);
        pressure_level(model, level, stage);
    }
    DAMN_LOG_SCOPE(1, "Simulator::ohm");
    detail::ohm_level<electromag, opts>(model, level);
}

} // namespace plamn::solver::hybrid

namespace plamn::solver::hybrid::detail
{
// one patch's moments deposited by its layout's depositor: type and its arguments as
//  core::ParticlesDepositor takes them
template<auto opts, core::ParticleType type>
void deposit_patch(auto& patch, auto const... args)
{
    using Patch_t = HybridModel<opts>::Patch_t;
    simulator::PatchAccessor<Patch_t, &Patch_t::em> accessor{patch};
    core::ParticlesDepositor<Patch_t::depositor_spec, decltype(accessor)> depositor{accessor};
    depositor.template operator()<type>(args...).join();
}

// a level's moments deposited by its layout's depositor (the domain particles' zeroes them first):
//  type and its arguments as core::ParticlesDepositor takes them; each patch's time into the
//  decomposition log's busy time. Under scope timing (phlop: one thread a rank) exec.serial
template<auto opts, core::ParticleType type>
void deposit_level(auto& level, auto const... args)
{
    using Patch_t       = HybridModel<opts>::Patch_t;
    using LevelData_t   = HybridModel<opts>::LevelData_t;
    auto constexpr spec = Patch_t::depositor_spec;
    simulator::LevelAccessor<LevelData_t, Patch_t, &Patch_t::em> accessor{level.data()};
    auto const deposit = [&]<core::DepositorSpec spec_>() {
        core::ParticlesDepositor<spec_, decltype(accessor)> depositor{accessor};
        depositor.template operator()<type>(args...).join();
        level.busy(depositor.seconds());
    };
    if (damn::mpi::scope_timing_active())
        deposit.template operator()<core::DepositorSpec{spec.layout, spec.alloc,
                                                        core::ExecSpec{spec.exec.backend, true}}>();
    else
        deposit.template operator()<spec>();
}

// the level ghost particles split from the coarser level at both ends of its step, weighted
// linearly in time: each held by one patch, deposited once,
// before the border sums complete every patch's copy
template<auto opts>
void deposit_level_ghosts(auto& level, double const t)
{
    if (level.number() == 0)
        return;
    auto alpha = level.alpha(t);
    if (alpha < -1e-10 or alpha > 1 + 1e-10)
        throw std::runtime_error("plamn Simulator: level ghost time interpolation coefficient "
                                 + std::to_string(alpha));
    alpha = std::clamp(alpha, 0., 1.);
    level.per_patch_threaded(
        [&](auto& patch) { deposit_patch<opts, core::ParticleType::LevelGhost>(patch, alpha); });
}

namespace detail
{
    // a patch's electromag (em, emPred or emAvg): B then E, component by component
    template<auto member>
    inline constexpr auto electromag_of = [](auto& patch, auto& fields) {
        fields.add((patch.*member).B);
        fields.add((patch.*member).E);
    };

    // emAvg = average(em, emPred): unified memory, the whole level's at once (one kernel)
    template<auto opts>
        requires(opts.alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
    void average_electromag(auto& level)
    {
        using Patch_t     = HybridModel<opts>::Patch_t;
        auto constexpr am = opts.alloc_mode;
        auto const em     = core::level_of<am>(level, electromag_of<&Patch_t::em>);
        auto const pred   = core::level_of<am>(level, electromag_of<&Patch_t::emPred>);
        core::level_of<am>(level, electromag_of<&Patch_t::emAvg>).average(em, pred);
    }
    // host memory: per patch
    template<auto opts>
        requires(opts.alloc_mode == damn::AllocatorMode::CPU)
    void average_electromag(auto& level)
    {
        level.per_patch_threaded([](auto& patch) {
            for (std::size_t i = 0; i < 3; ++i)
            {
                core::average(patch.em.B[i], patch.emPred.B[i], patch.emAvg.B[i]);
                core::average(patch.em.E[i], patch.emPred.E[i], patch.emAvg.E[i]);
            }
        });
    }
} // namespace detail

template<auto opts>
void average(auto& level, double const t, double const dt)
{
    DAMN_LOG_SCOPE(1, "Simulator::average_");
    detail::average_electromag<opts>(level);
    level.fill_electric_ghosts("EMAvg_E", t + dt / 2);
}

namespace detail
{
    // every patch's domain particles deposited (after the exchange), their patch ghosts dropped:
    //  AoSMapped on the host a patch a pool (per_patch_threaded), the others as the level's
    //  depositor does (deposit_level: device memory one kernel a patch, host SoAChunked one work
    //  graph)
    template<auto opts>
    void deposit_domains(auto& level)
    {
        using Patch_t = HybridModel<opts>::Patch_t;
        if constexpr (opts.alloc_mode == damn::AllocatorMode::CPU and Patch_t::per_patch_mover)
            level.per_patch_threaded([](auto& patch) {
                for (auto& pop : patch.ions)
                    pop.patchGhostParticles().clear();
                hybrid::detail::deposit_patch<opts, core::ParticleType::Domain>(patch);
            });
        else
        {
            for (auto& patch : level.data().data)
                for (auto& pop : patch->ions)
                    pop.patchGhostParticles().clear();
            deposit_level<opts, core::ParticleType::Domain>(level);
        }
    }
} // namespace detail

template<auto opts>
void move_ions(HybridModel<opts>& model, auto& level, double const t, double const dt,
               core::UpdaterMode const mode)
{
    using Patch_t = HybridModel<opts>::Patch_t;
    DAMN_LOG_SCOPE(1, "Simulator::move_ions");
    {
        DAMN_LOG_SCOPE(1, "Simulator::move_ions::push"); // and deposit
        auto const move = [&](auto& accessor, auto const& boxings) {
            using Accessor_t = std::remove_cvref_t<decltype(accessor)>;
            core::ParticlesSynchronisedMover<Patch_t::mover_spec, Accessor_t> mover{accessor};
            if (mode == core::UpdaterMode::domain_only)
                mover.move_copy(boxings, dt);
            else
                mover.move(boxings, dt);
        };
        if constexpr (Patch_t::per_patch_mover)
            level.per_patch_threaded([&](auto& patch) {
                simulator::PatchAccessor<Patch_t, &Patch_t::emAvg> accessor{patch};
                move(accessor, core::OnePatchBoxings{*patch.boxing});
            });
        else
        { // the level's patches at once, each with its boxing by patch id
            auto& data        = level.data();
            using LevelData_t = HybridModel<opts>::LevelData_t;
            simulator::LevelAccessor<LevelData_t, Patch_t, &Patch_t::emAvg> accessor{data};
            // the patches' boxings (and their device box lists), kept per decomposition
            auto& boxings = model.level_boxings[static_cast<int>(level.number())];
            if (boxings.generation != level.generation())
                boxings.rebuild(level.generation(), accessor, data);
            move(accessor, boxings);
        }
    }
    if (mode != core::UpdaterMode::domain_only)
    {
        // every particle deposited once, by the patch owning its cell (the domain_only
        //  predictor deposits its pushed copies in the updater)
        {
            DAMN_LOG_SCOPE(2, "Simulator::move_ions::gather_leaving");
            level.copy(damn::amr::gather_leaving, model.particle_routes->gather_leaving);
        }
        DAMN_LOG_SCOPE(2, "Simulator::move_ions::deposit_domain");
        detail::deposit_domains<opts>(level);
    }

    // then the border sums: every patch's copy of a node the same
    {
        DAMN_LOG_SCOPE(2, "Simulator::move_ions::deposit_level_ghosts");
        deposit_level_ghosts<opts>(level, t + dt);
    }
    fill_ion_borders(level);
    compute_moments<opts>(level);
}

// B predicted (into emPred) or corrected (into em) from E by Faraday, then its ghosts,
//  J, the electrons and E
template<auto B_to, auto opts>
void faraday_ampere_ohm(HybridModel<opts> const& model, auto& level, auto&& E_of,
                        std::string const& key, double const t, double const dt,
                        ClosureStage::Kind const stage)
{
    {
        DAMN_LOG_SCOPE(1, "Simulator::faraday");
        faraday_level<B_to, opts>(level, E_of, dt);
    }
    level.fill_magnetic_ghosts(key, t + dt);
    ampere_ohm<B_to>(model, level, {stage, t, dt});
}

} // namespace plamn::solver::hybrid::detail

namespace plamn::solver
{
template<auto opts>
void advance(HybridModel<opts>& model, auto&& level, double const t, double const dt)
{
    using Patch_t   = HybridModel<opts>::Patch_t;
    namespace d     = hybrid::detail;
    auto const E    = [](auto& patch) -> auto& { return patch.em.E; };
    auto const Eavg = [](auto& patch) -> auto& { return patch.emAvg.E; };
    {
        DAMN_LOG_SCOPE(1, "Simulator::predictor1_");
        d::faraday_ampere_ohm<&Patch_t::emPred>(model, level, E, "EMPred_B", t, dt,
                                                hybrid::ClosureStage::first);
    }
    DAMN_SUPER_DEBUG_DO(level.sums("predictor1", t);)
    d::average<opts>(level, t, dt);
    DAMN_SUPER_DEBUG_DO(level.sums("average1", t);)
    d::move_ions(model, level, t, dt, core::UpdaterMode::domain_only);
    DAMN_SUPER_DEBUG_DO(level.sums("moments1", t);)
    {
        DAMN_LOG_SCOPE(1, "Simulator::predictor2_");
        d::faraday_ampere_ohm<&Patch_t::emPred>(model, level, Eavg, "EMPred_B", t, dt,
                                                hybrid::ClosureStage::middle);
    }
    DAMN_SUPER_DEBUG_DO(level.sums("predictor2", t);)
    d::average<opts>(level, t, dt);
    DAMN_SUPER_DEBUG_DO(level.sums("average2", t);)
    d::move_ions(model, level, t, dt, core::UpdaterMode::all);
    DAMN_SUPER_DEBUG_DO(level.sums("moments2", t);)
    {
        DAMN_LOG_SCOPE(1, "Simulator::corrector_");
        d::faraday_ampere_ohm<&Patch_t::em>(model, level, Eavg, "EM_B", t, dt,
                                            hybrid::ClosureStage::last);
        level.fill_electric_ghosts("EM_E", t + dt);
    }
    DAMN_SUPER_DEBUG_DO(level.sums("corrector", t);)
}

} // namespace plamn::solver

#endif // PLAMN_SOLVER_HYBRID_ADVANCE_HPP
