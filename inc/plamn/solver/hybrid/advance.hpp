#ifndef PLAMN_SOLVER_HYBRID_ADVANCE_HPP
#define PLAMN_SOLVER_HYBRID_ADVANCE_HPP

// a hybrid level's step, and the steps that initialize and regrid a level
//  reuses: doc/solver/hybrid/advance.md

#include "plamn/core/data/electrons/closures.hpp"
#include "plamn/core/data/electrons/electrons.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/ampere/ampere_transformer.hpp"
#include "plamn/core/numerics/faraday/faraday_transformer.hpp"
#include "plamn/core/numerics/ion_friction/ion_friction_transformer.hpp"
#include "plamn/core/numerics/ohm/ohm_transformer.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"
#include "plamn/core/tuning.hpp"

#include "plamn/solver/hybrid/electron/closures.hpp"
#include "plamn/solver/hybrid/level.hpp"
#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/hybrid/moments.hpp"
#include "plamn/solver/hybrid/stages.hpp"
#include "plamn/solver/work_timeline.hpp"

#include "plamn/simulator/level_accessor.hpp"

#include "damn/amr/copy_dao.hpp"
#include "damn/amr/leases.hpp"
#include "damn/amr/level_transform.hpp"
#include "damn/amr/untiled.hpp"
#include "damn/comm/def.hpp"
#include "damn/comm/reduce.hpp"
#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/executor.hpp"
#include "damn/core/exec/work_graph.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/mpi/held_copy.hpp"
#include "damn/mpi/scope_timing.hpp"

#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

namespace damn::mpi
{
enum class Lane : std::uint8_t;
} // namespace damn::mpi


namespace plamn::solver::hybrid
{
// fn(level) on each of its clusters (HybridLevel::clusters, cluster_of) in turn, else on the level:
//  a step's work between its copies, the copies the level's
void each_cluster(auto& level, auto&& fn)
{
    if (!level.clusters)
        return fn(level);
    for (auto const& patches : *level.clusters)
    {
        auto part = level.cluster_of(patches);
        fn(part);
    }
}

void fill_ion_borders(auto&& level)
{
    // the first exchange after the push: waits here are other ranks' longer pushes
    DAMN_LOG_SCOPE(1, "Simulator::fill_ion_borders_");
    level.copy(damn::amr::sum_borders, "IonPopBorderSum");
}
} // namespace plamn::solver::hybrid


namespace plamn::solver::hybrid::detail
{
// J = curl B on every tile of the level, from its sets' layouts (damn::amr::level_transform:
//  one launch on the device)
template<auto electromag, auto opts>
void ampere_level(auto& level)
{
    damn::amr::level_transform::on_level<typename HybridModel<opts>::Patch_t>(
        core::HybridAmpereTransformer{}, level,
        [](auto& patch) { return std::tie((patch.*electromag).B, patch.J); });
}
// the electrons' Ve on every tile of the level, from its sets' layouts (their Pe: the
//  model's closure, pressure_level)
template<auto opts>
void electrons_level(auto& level)
{
    damn::amr::level_transform::on_level<typename HybridModel<opts>::Patch_t>(
        core::ElectronVelocityTransformer{}, level, [](auto& patch) {
            auto& electrons = patch.electrons();
            return std::tie(electrons.density(), patch.J, patch.ions.chargeFlux(),
                            electrons.velocity());
        });
}

// Bnew = B - dt curl E on every tile of the level, from its sets' layouts
template<auto B_to, auto opts>
void faraday_level(auto& level, auto const& E_of, double const dt)
{
    damn::amr::level_transform::on_level<typename HybridModel<opts>::Patch_t>(
        core::FaradayTransformer{dt}, level,
        [&](auto& patch) { return std::tie(patch.em.B, E_of(patch), (patch.*B_to).B); });
}

// E from Ohm's law on every tile of the level, from its sets' layouts
template<auto electromag, auto opts>
void ohm_level(HybridModel<opts> const& model, auto& level)
{
    damn::amr::level_transform::on_level<typename HybridModel<opts>::Patch_t>(
        core::OhmTransformer{*model.ohm, core::hybrid::isothermal_Te(*model.electron_closure)},
        level, [](auto& patch) {
            auto& em = patch.*electromag;
            return std::tie(patch.electrons().density(), patch.ions.chargeFlux(),
                            patch.electrons().pressure(), em.B, patch.J, em.E);
        });
}
} // namespace plamn::solver::hybrid::detail


namespace plamn::solver::hybrid
{
// J from B (Ampere, on the physical box + 1: what Ohm reads, so J is never exchanged), the
// electrons from the ions and J, then E from Ohm's law; electromag: the HybridPatch member
// holding the B used and the E computed, the model's (em) or the predicted one (emPred)
template<auto electromag, auto opts>
void ampere_ohm(HybridModel<opts> const& model, auto&& level, ClosureStage const& stage = {})
{
    // one loop each, so each has its own scope (time, counters)
    {
        DAMN_LOG_SCOPE(1, "Simulator::ampere");
        TimelinePhase const op_ampere{level.timeline, level.ln, "op", "ampere"};
        detail::ampere_level<electromag, opts>(level);
    }
    {
        DAMN_LOG_SCOPE(1, "Simulator::electrons");
        {
            TimelinePhase const op_electrons{level.timeline, level.ln, "op", "electrons"};
            detail::electrons_level<opts>(level);
        }
        TimelinePhase const op_pressure{level.timeline, level.ln, "op", "pressure"};
        pressure_level(model, level, stage);
    }
    DAMN_LOG_SCOPE(1, "Simulator::ohm");
    TimelinePhase const op_ohm{level.timeline, level.ln, "op", "ohm"};
    detail::ohm_level<electromag, opts>(model, level);
}

// clusters coupling lag: the rest's stages its step held back (HybridLevel::lag), if any; after
//  the finer level's steps
template<auto opts>
void finish_lagged(HybridModel<opts>& model, auto&& level);
// with an executor, n more of them (the same points on every rank)
template<auto opts>
void progress_lagged(auto&& level, std::size_t n);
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
    simulator::LevelAccessor<LevelData_t, Patch_t, &Patch_t::em> accessor{level.data(), level.only};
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
// the level ghosts' time weight at t
inline double level_ghost_alpha(auto& level, double const t)
{
    auto const alpha = level.alpha(t);
    if (alpha < -1e-10 or alpha > 1 + 1e-10)
        throw std::runtime_error("plamn Simulator: level ghost time interpolation coefficient "
                                 + std::to_string(alpha));
    return std::clamp(alpha, 0., 1.);
}

template<auto opts>
void deposit_level_ghosts(auto& level, double const t)
{
    if (level.number() == 0)
        return;
    auto const alpha = level_ghost_alpha(level, t);
    level.per_patch_threaded(
        [&](auto& patch) { deposit_patch<opts, core::ParticleType::LevelGhost>(patch, alpha); },
        "deposit_level_ghosts");
}

// emAvg = average(em, emPred), over the level's regions component by component
template<auto opts>
void average_electromag(auto& level)
{
    auto const average = [&](auto const get) {
        damn::amr::level_transform::on_regions<typename HybridModel<opts>::Patch_t>(
            level,
            [&](auto& patch) {
                return std::tie(get(patch.emAvg), get(patch.em), get(patch.emPred));
            },
            [] DAMN_ALL(double& avg, double const a, double const b) { avg = (a + b) * .5; });
    };
    for (std::size_t i = 0; i < 3; ++i)
    {
        average([i](auto& em) -> auto& { return em.B[i]; });
        average([i](auto& em) -> auto& { return em.E[i]; });
    }
}

// every patch's domain particles deposited (after the exchange), their patch ghosts dropped:
//  AoSMapped on the host a patch a pool (per_patch_threaded), the others as the level's
//  depositor does (deposit_level: device memory one kernel a patch, host SoAChunked one work
//  graph)
template<auto opts>
void deposit_domains(auto& level)
{
    using Patch_t   = HybridModel<opts>::Patch_t;
    bool const keep = level.keep_leavers;
    if constexpr (opts.alloc_mode == damn::AllocatorMode::CPU and Patch_t::per_patch_mover)
        level.per_patch_threaded(
            [keep](auto& patch) {
                if (!keep)
                    for (auto& pop : patch.ions)
                        pop.patchGhostParticles().clear();
                hybrid::detail::deposit_patch<opts, core::ParticleType::Domain>(patch);
            },
            "deposit_domains");
    else
    {
        level.per_patch([keep](auto& patch) {
            if (keep)
                return;
            for (auto& pop : patch.ions)
                if constexpr (core::is_tiled(opts.layout_mode)
                              and requires { pop.patchGhostParticles().empty_in_place(); })
                    pop.patchGhostParticles().empty_in_place(); // the next sync's room
                else
                    pop.patchGhostParticles().clear();
        });
        deposit_level<opts, core::ParticleType::Domain>(level);
    }
}

// host memory, per patch movers: a patch's deposits (its domain particles' if domains, their
//  patch ghosts dropped first; its level ghosts' at t) in one task, per patch the same
//  deposits in the same order whatever runs them
template<auto opts>
auto deposit_patch_fn(auto& level, double const t, bool const domains)
{
    bool const ghosts  = level.number() != 0;
    double const alpha = ghosts ? level_ghost_alpha(level, t) : 0.;
    bool const keep    = level.keep_leavers;
    return [=](auto& patch) {
        if (domains)
        {
            if (!keep)
                for (auto& pop : patch.ions)
                    pop.patchGhostParticles().clear();
            hybrid::detail::deposit_patch<opts, core::ParticleType::Domain>(patch);
        }
        if (ghosts)
            hybrid::detail::deposit_patch<opts, core::ParticleType::LevelGhost>(patch, alpha);
    };
}

// the particles the push left in other tiles' cells (SoAChunkedWinTS's halos, deposited where
//  they are) to the tiles owning them, on the push's accessor (its graph). With graph threads:
//  on a thread of its own over k of the rank's T threads (it and graph threads 1 .. k - 1;
//  PLAMN_SETTLE_THREADS, default T - 1), the calling thread kept to the others (rest: itself
//  and threads k + 1 ..) while the moments' borders sum, the settle's future to wait on. One
//  thread a rank, or PLAMN_SETTLE_THREADS=0: now, no future
template<auto opts>
std::future<void> settle(auto& level, std::optional<damn::core::WorkersScope>& rest)
{
    using Patch_t     = HybridModel<opts>::Patch_t;
    using LevelData_t = HybridModel<opts>::LevelData_t;
    using Accessor_t  = simulator::LevelAccessor<LevelData_t, Patch_t, &Patch_t::emIons>;
    using Mover_t     = core::ParticlesSynchronisedMover<Patch_t::mover_spec, Accessor_t>;
    if constexpr (!Mover_t::settles)
        return {};
    else
    {
        Accessor_t accessor{level.data(), level.only};
        auto run            = Mover_t{accessor}.settler(); // its graph: this thread's
        std::size_t const T = damn::core::GraphWorkers::INSTANCE().all();
        std::size_t const wanted
            = core::tuning().settle_threads.value_or(std::numeric_limits<std::size_t>::max());
        if (T == 1 or wanted == 0)
        {
            DAMN_LOG_SCOPE(2, "Simulator::move_ions::settle");
            run();
            return {};
        }
        std::size_t const k = std::clamp<std::size_t>(wanted, 1, T - 1);
        rest.emplace(damn::core::WorkerRange{k + 1, T - 1 - k});
        return std::async(std::launch::async, [run, k]() mutable {
            DAMN_LOG_SCOPE(2, "Simulator::move_ions::settle");
            damn::core::WorkersScope const scope{{1, k - 1}};
            run();
        });
    }
}

// a cluster's settle, on the calling thread (an executor task's, or the cluster's loop)
template<auto opts>
void settle_cluster(auto& level)
{
    using Patch_t     = HybridModel<opts>::Patch_t;
    using LevelData_t = HybridModel<opts>::LevelData_t;
    using Accessor_t  = simulator::LevelAccessor<LevelData_t, Patch_t, &Patch_t::emIons>;
    using Mover_t     = core::ParticlesSynchronisedMover<Patch_t::mover_spec, Accessor_t>;
    if constexpr (!Patch_t::per_patch_mover)
        if constexpr (Mover_t::settles)
        {
            DAMN_LOG_SCOPE(2, "Simulator::move_ions::settle");
            Accessor_t accessor{level.data(), level.only};
            Mover_t{accessor}.settle();
        }
}

// the ions' push E of a tiled patch under resistivity (ion_push_field_level): E and B on its own
//  untiled temporaries, the result written back into every tile's ghost box at their release
void ion_push_field_untiled(core::IonFrictionTransformer const& friction, auto& patch)
{
    static constexpr std::array<char const*, 3> ions{"EMIons_E_x", "EMIons_E_y", "EMIons_E_z"};
    static constexpr std::array<char const*, 3> E{"EMAvg_E_x", "EMAvg_E_y", "EMAvg_E_z"};
    static constexpr std::array<char const*, 3> B{"EMAvg_B_x", "EMAvg_B_y", "EMAvg_B_z"};
    auto& untiled     = patch.ion_push_untiled;
    auto const vector = [&](auto const& names, auto& grids, damn::amr::Lease const how) {
        using Field_t
            = std::remove_cvref_t<decltype(untiled.lease(names[0], grids[0], patch.layout, how))>;
        return damn::core::basic::TensorField<Field_t, 1>{
            std::array<Field_t, 3>{untiled.lease(names[0], grids[0], patch.layout, how),
                                   untiled.lease(names[1], grids[1], patch.layout, how),
                                   untiled.lease(names[2], grids[2], patch.layout, how)}};
    };
    untiled.mark();
    try
    {
        auto Eions = vector(ions, *patch.ionsE, damn::amr::Lease::fill);
        friction(patch.layout, vector(E, patch.avgE, damn::amr::Lease::read),
                 vector(B, patch.avgB, damn::amr::Lease::read), Eions);
    }
    catch (...)
    {
        untiled.drop_since_mark();
        throw;
    }
    untiled.release();
}

// the ions' E (emIons) under resistivity, emAvg's E less eta curl(emAvg's B), on a patch and on
//  the level (cluster): before each push, its ghosts from emAvg's (filled by then). Without:
//  emIons is emAvg, nothing to do
template<auto opts>
void ion_push_field(HybridModel<opts> const& model, auto& patch)
{
    if (!model.ohm->isResistive())
        return;
    core::IonFrictionTransformer{model.ohm->eta}(patch.layout, patch.emAvg.E, patch.emAvg.B,
                                                 patch.emIons.E);
}
template<auto opts>
void ion_push_field_level(HybridModel<opts> const& model, auto& level)
{
    using Patch_t = HybridModel<opts>::Patch_t;
    if (!model.ohm->isResistive())
        return;
    core::IonFrictionTransformer const friction{model.ohm->eta};
    if constexpr (damn::amr::TiledFieldsPatch<Patch_t>)
    {
        // a tile's particles read its ghosts up to the outer layer, where a tile's own curl(B)
        //  would lack the neighbours' B: on the untiled patch
        level.per_patch([&](auto& patch) { ion_push_field_untiled(friction, patch); });
    }
    else
        damn::amr::level_transform::on_level<Patch_t>(friction, level, [](auto& patch) {
            return std::tie(patch.emAvg.E, patch.emAvg.B, patch.emIons.E);
        });
}

// a level's (cluster's) particles pushed by dt with emIons on the mover: mode domain_only its
//  predictor's copies (deposited by the updater), all the particles themselves
template<auto opts>
void move_with(auto& accessor, auto const& boxings, core::UpdaterMode const mode, double const dt)
{
    using Patch_t    = HybridModel<opts>::Patch_t;
    using Accessor_t = std::remove_cvref_t<decltype(accessor)>;
    core::ParticlesSynchronisedMover<Patch_t::mover_spec, Accessor_t> mover{accessor};
    if (mode == core::UpdaterMode::domain_only)
        mover.move_copy(boxings, dt);
    else
        mover.move(boxings, dt);
}

// a patch's push, per patch movers
template<auto opts>
auto push_patch(HybridModel<opts> const& model, core::UpdaterMode const mode, double const dt)
{
    using Patch_t = HybridModel<opts>::Patch_t;
    return [=, &model](auto& patch) {
        ion_push_field<opts>(model, patch);
        simulator::PatchAccessor<Patch_t, &Patch_t::emIons> accessor{patch};
        move_with<opts>(accessor, core::OnePatchBoxings{*patch.boxing}, mode, dt);
    };
}

// the level's (cluster's) push: per patch movers a patch a task, the others the patches at once,
//  each with its boxing by patch id (the level's, kept per decomposition)
template<auto opts>
void push(HybridModel<opts>& model, auto& level, double const dt, core::UpdaterMode const mode)
{
    using Patch_t = HybridModel<opts>::Patch_t;
    DAMN_LOG_SCOPE(1, "Simulator::move_ions::push"); // and deposit
    if constexpr (Patch_t::per_patch_mover)
        level.per_patch_threaded(push_patch<opts>(model, mode, dt), "push");
    else
    {
        ion_push_field_level<opts>(model, level);
        auto& data        = level.data();
        using LevelData_t = HybridModel<opts>::LevelData_t;
        using Accessor_t  = simulator::LevelAccessor<LevelData_t, Patch_t, &Patch_t::emIons>;
        auto& boxings     = [&]() -> auto& {
            static std::mutex mutex; // clusters' pushes as executor tasks: one inserts, rebuilds
            std::scoped_lock const lock{mutex};
            auto& kept = model.level_boxings[static_cast<int>(level.number())];
            if (kept.generation != level.generation())
            {
                Accessor_t all{data};
                kept.rebuild(level.generation(), all, data);
            }
            return kept;
        }();
        Accessor_t accessor{data, level.only};
        if constexpr (opts.alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
            if (level.only) // the device box lists in the cluster's order
                return move_with<opts>(accessor, boxings.of(accessor), mode, dt);
        move_with<opts>(accessor, boxings, mode, dt);
    }
}

// the level's (cluster's) deposits after a push at t: domains (after the particles leaving
//  their patches arrived) and the level ghosts; every particle deposited once, by the patch
//  owning its cell (the domain_only predictor's in the updater)
template<auto opts>
void deposits(auto& level, double const t, bool const domains)
{
    using Patch_t = HybridModel<opts>::Patch_t;
    if constexpr (Patch_t::per_patch_mover and opts.alloc_mode == damn::AllocatorMode::CPU)
        level.per_patch_threaded(detail::deposit_patch_fn<opts>(level, t, domains),
                                 "deposit_and_sum");
    else
    {
        if (domains)
        {
            DAMN_LOG_SCOPE(2, "Simulator::move_ions::deposit_domain");
            detail::deposit_domains<opts>(level);
        }
        DAMN_LOG_SCOPE(2, "Simulator::move_ions::deposit_level_ghosts");
        deposit_level_ghosts<opts>(level, t);
    }
}

// the border sums after the deposits, every patch's copy of a node the same; after a push
//  (settles) the particles left in other tiles' cells settled beside them (SoAChunkedWinTS)
template<auto opts>
void sum_borders(auto& level, bool const settles)
{
    using Patch_t = HybridModel<opts>::Patch_t;
    std::future<void> settled;                    // the settle on its own thread, if it is
    std::optional<damn::core::WorkersScope> rest; //  meanwhile, this thread's graph threads
    if constexpr (!Patch_t::per_patch_mover)
        if (settles and !level.clusters) // else each cluster at its deposit
            settled = detail::settle<opts>(level, rest);
    fill_ion_borders(level);
    if (settled.valid()) // every particle in its tile before anything reads them
    {
        DAMN_LOG_SCOPE(2, "Simulator::move_ions::settled");
        settled.get();
    }
}

// stage k's work on level, a cluster of it or all of it (HybridLevel::only): stages.hpp
template<auto opts>
void compute_stage(HybridModel<opts>& model, auto& level, StepStage const k, double const t,
                   double const dt)
{
    TimelinePhase const in{level.timeline, level.ln, "stage",
                           step_stage_names[static_cast<std::size_t>(k)]};
    using Patch_t      = HybridModel<opts>::Patch_t;
    using Kind         = ClosureStage::Kind;
    auto const E       = [](auto& patch) -> auto& { return patch.em.E; };
    auto const Eavg    = [](auto& patch) -> auto& { return patch.emAvg.E; };
    auto const average = [&] {
        DAMN_LOG_SCOPE(1, "Simulator::average_");
        TimelinePhase const op_average{level.timeline, level.ln, "op", "average"};
        detail::average_electromag<opts>(level);
    };
    switch (k)
    {
        case StepStage::faraday1: {
            DAMN_LOG_SCOPE(1, "Simulator::predictor1_");
            DAMN_LOG_SCOPE(1, "Simulator::faraday");
            {
                TimelinePhase const op_faraday{level.timeline, level.ln, "op", "faraday"};
                faraday_level<&Patch_t::emPred, opts>(level, E, dt);
            }
            return;
        }
        case StepStage::ohm_average1: {
            {
                DAMN_LOG_SCOPE(1, "Simulator::predictor1_");
                ampere_ohm<&Patch_t::emPred>(model, level, {Kind::first, t, dt});
            }
            average();
            return;
        }
        case StepStage::push1: {
            DAMN_LOG_SCOPE(1, "Simulator::move_ions");
            push<opts>(model, level, dt, core::UpdaterMode::domain_only);
            deposits<opts>(level, t + dt, false);
            return;
        }
        case StepStage::faraday2: {
            {
                TimelinePhase const op_moments{level.timeline, level.ln, "op", "moments"};
                compute_moments<opts>(level);
            }
            DAMN_LOG_SCOPE(1, "Simulator::predictor2_");
            DAMN_LOG_SCOPE(1, "Simulator::faraday");
            {
                TimelinePhase const op_faraday{level.timeline, level.ln, "op", "faraday"};
                faraday_level<&Patch_t::emPred, opts>(level, Eavg, dt);
            }
            return;
        }
        case StepStage::ohm_average2: {
            {
                DAMN_LOG_SCOPE(1, "Simulator::predictor2_");
                ampere_ohm<&Patch_t::emPred>(model, level, {Kind::middle, t, dt});
            }
            average();
            return;
        }
        case StepStage::push2: {
            DAMN_LOG_SCOPE(1, "Simulator::move_ions");
            push<opts>(model, level, dt, core::UpdaterMode::all);
            return;
        }
        case StepStage::deposit2: {
            DAMN_LOG_SCOPE(1, "Simulator::move_ions");
            deposits<opts>(level, t + dt, true);
            if (level.only) // a cluster's halos its own: settled now, not with the level's sums
                detail::settle_cluster<opts>(level);
            return;
        }
        case StepStage::corrector: {
            {
                TimelinePhase const op_moments{level.timeline, level.ln, "op", "moments"};
                compute_moments<opts>(level);
            }
            DAMN_LOG_SCOPE(1, "Simulator::corrector_");
            DAMN_LOG_SCOPE(1, "Simulator::faraday");
            {
                TimelinePhase const op_faraday{level.timeline, level.ln, "op", "faraday"};
                faraday_level<&Patch_t::em, opts>(level, Eavg, dt);
            }
            return;
        }
        case StepStage::ohm3: {
            DAMN_LOG_SCOPE(1, "Simulator::corrector_");
            ampere_ohm<&Patch_t::em>(model, level, {Kind::last, t, dt});
            return;
        }
    }
}

// stage k's copy, on the level
template<auto opts>
void exchange_stage(HybridModel<opts>& model, auto& level, StepStage const k, double const t,
                    double const dt)
{
    TimelinePhase const in{level.timeline, level.ln, "copy",
                           step_stage_names[static_cast<std::size_t>(k)]};
    switch (k)
    {
        case StepStage::faraday1: return level.fill_magnetic_ghosts("EMPred_B", t + dt);
        case StepStage::faraday2: {
            level.fill_moment_level_ghosts(t + dt);
            return level.fill_magnetic_ghosts("EMPred_B", t + dt);
        }
        case StepStage::ohm_average1:
        case StepStage::ohm_average2: return level.fill_electric_ghosts("EMAvg_E", t + dt / 2);
        case StepStage::push1: return sum_borders<opts>(level, false);
        case StepStage::push2: {
            DAMN_LOG_SCOPE(2, "Simulator::move_ions::gather_leaving");
            return level.copy(damn::amr::gather_leaving, model.particle_routes->gather_leaving);
        }
        case StepStage::deposit2: return sum_borders<opts>(level, true);
        case StepStage::corrector: {
            level.fill_moment_level_ghosts(t + dt);
            return level.fill_magnetic_ghosts("EM_B", t + dt);
        }
        case StepStage::ohm3: return level.fill_electric_ghosts("EM_E", t + dt);
    }
}

// stage k on the whole level: per patch movers on the host, a copy in flight while the patches
//  run in the level's work mode (per_patch_then_copy), else the work then the copy
template<auto opts>
void level_stage(HybridModel<opts>& model, auto& level, StepStage const k, double const t,
                 double const dt)
{
    using Patch_t      = HybridModel<opts>::Patch_t;
    auto constexpr cpu = opts.alloc_mode == damn::AllocatorMode::CPU;
    if constexpr (Patch_t::per_patch_mover)
    {
        if (k == StepStage::push2) // a patch's leavers sent once it is pushed
        {
            DAMN_LOG_SCOPE(1, "Simulator::move_ions");
            DAMN_LOG_SCOPE(1, "Simulator::move_ions::push");
            return level.per_patch_then_copy(push_patch<opts>(model, core::UpdaterMode::all, dt),
                                             damn::amr::gather_leaving,
                                             model.particle_routes->gather_leaving, "push");
        }
        if constexpr (cpu)
            if (k == StepStage::push1 or k == StepStage::deposit2)
            {
                DAMN_LOG_SCOPE(1, "Simulator::move_ions");
                if (k == StepStage::push1)
                    push<opts>(model, level, dt, core::UpdaterMode::domain_only);
                DAMN_LOG_SCOPE(1, "Simulator::fill_ion_borders_"); // with the deposits
                return level.per_patch_then_copy(
                    detail::deposit_patch_fn<opts>(level, t + dt, k == StepStage::deposit2),
                    damn::amr::sum_borders, "IonPopBorderSum", "deposit_and_sum");
            }
    }
    compute_stage<opts>(model, level, k, t, dt);
    exchange_stage<opts>(model, level, k, t, dt);
}

// stage k's copy held over the step's stages (hierarchy/held_copy.hpp), on a lane of its own
template<auto opts>
std::unique_ptr<damn::mpi::HeldCopy> held_stage_copy(HybridModel<opts>& model, auto& level,
                                                     StepStage k);

// stage k's copy: held by a level step's stages, a cluster at a time. The level's coarsest (no
//  level ghosts refined from a coarser one), on the host, its particles moved by the push alone
//  (no settle after: SoAChunkedWinTS)
template<auto opts>
MKN_KUL_FN_SIG_RET bool holds_stage_copies(auto const& level);
template<auto opts>
void advance_lagged(HybridModel<opts>& model, auto& level, double t, double dt);
template<auto opts>
void seed_lagged(auto& level);
template<auto opts>
void lagged_chain(HybridModel<opts>& model, auto& level, auto& chain);
template<typename Level>
struct LagChain;

template<auto opts>
void lag_chunks(auto& level);
template<auto opts>
void lagged_stages(HybridModel<opts>& model, auto& level, std::size_t c, std::size_t from,
                   std::size_t to, double t, double dt, bool whole_last);
template<auto opts>
void border_fields(HybridModel<opts>& model, auto& level, auto&& fn);
template<auto opts>
void swap_deposits(HybridModel<opts>& model, auto& level, bool store);
template<auto opts>
void sum_over(HybridModel<opts>& model, auto& level, std::size_t graph,
              StepStage stage = StepStage::deposit2);
// fn with level's neighbours lag graph's (swapped in meanwhile) and its destinations the patches
//  filled (HybridLevel::filled)
void over_graph(auto& level, std::size_t graph, auto&& fn);


// a level step's stages for a driver (StageTable): level's clusters (HybridLevel::clusters),
//  else one, the level
template<auto opts, typename Level>
struct LevelStages final : StageTable
{
    LevelStages(HybridModel<opts>& model_, Level& level_, double const t_, double const dt_)
        : model{model_}
        , level{level_}
        , t{t_}
        , dt{dt_}
        , n{level_.clusters ? level_.clusters->size() : 1}
        , held_{level_.clusters and holds_stage_copies<opts>(level_)}
    {
        for (auto& c : computed)
            c.assign(n, false);
        waited.fill(0);
    }

    std::size_t clusters() const override { return n; }
    bool held() const override { return held_; }
    bool coupled(std::size_t const c) const override
    {
        return level.coupled and c < level.coupled->size() and (*level.coupled)[c];
    }
    void compute(std::size_t k, std::size_t c) override;
    void exchange(std::size_t k) override;
    bool ready(std::size_t k, std::size_t c) override;
    // every stage's copy done (held: finished now, once every cluster computed it), else throws
    void check_done();

    HybridModel<opts>& model;
    Level& level;
    double t, dt;
    std::size_t n;
    std::array<std::vector<bool>, n_step_stages> computed{};
    std::array<bool, n_step_stages> exchanged{};

private:
    std::string name_(std::size_t k, std::size_t c) const;
    // held: stage k's copy finished
    void finish_(std::size_t k);

    bool held_ = false;
    std::array<std::unique_ptr<damn::mpi::HeldCopy>, n_step_stages> copies_{};
    std::array<std::size_t, n_step_stages> waited{}; // clusters written by stage k's copy
};

template<auto opts, typename Level>
std::string LevelStages<opts, Level>::name_(std::size_t const k, std::size_t const c) const
{
    return std::string{k < n_step_stages ? step_stage_names[k] : "?"} + " of cluster "
           + std::to_string(c);
}

template<auto opts, typename Level>
void LevelStages<opts, Level>::compute(std::size_t const k, std::size_t const c)
{
    if (k >= n_step_stages or c >= n)
        throw std::runtime_error("plamn step stages: no stage " + name_(k, c));
    if (computed[k][c])
        throw std::runtime_error("plamn step stages: " + name_(k, c) + " twice");
    if (k > 0 and !exchanged[k - 1])
    {
        if (!held_)
            throw std::runtime_error("plamn step stages: " + name_(k, c) + " before "
                                     + std::string{step_stage_names[k - 1]} + "'s copy");
        if (!computed[k - 1][c])
            throw std::runtime_error("plamn step stages: " + name_(k, c) + " before its "
                                     + std::string{step_stage_names[k - 1]});
        // its patches written by k - 1's copy: their sources (its neighbours') done, else throws
        copies_[k - 1]->wait((*level.clusters)[c]);
        if (++waited[k - 1] == n)
            finish_(k - 1);
    }
    auto const stage = static_cast<StepStage>(k);
    if (!level.clusters)
        compute_stage<opts>(model, level, stage, t, dt);
    else
    {
        auto part = level.cluster_of((*level.clusters)[c]);
        compute_stage<opts>(model, part, stage, t, dt);
    }
    computed[k][c] = true;
    if (held_)
    {
        if (!copies_[k])
            copies_[k] = held_stage_copy<opts>(model, level, stage);
        copies_[k]->done((*level.clusters)[c]);
    }
}

template<auto opts, typename Level>
bool LevelStages<opts, Level>::ready(std::size_t const k, std::size_t const c)
{
    if (k >= n_step_stages or c >= n or computed[k][c])
        return false;
    if (k == 0 or exchanged[k - 1])
        return true;
    return held_ and computed[k - 1][c] and copies_[k - 1]->ready((*level.clusters)[c]);
}

template<auto opts, typename Level>
void LevelStages<opts, Level>::finish_(std::size_t const k)
{
    if (!copies_[k]) // no cluster here: the copy still posts and receives this rank's part
        copies_[k] = held_stage_copy<opts>(model, level, static_cast<StepStage>(k));
    copies_[k]->finish();
    copies_[k].reset();
    exchanged[k] = true;
}

template<auto opts, typename Level>
void LevelStages<opts, Level>::exchange(std::size_t const k)
{
    if (k >= n_step_stages)
        throw std::runtime_error("plamn step stages: no stage " + std::to_string(k));
    std::string const name{step_stage_names[k]};
    if (exchanged[k])
        throw std::runtime_error("plamn step stages: " + name + "'s copy twice");
    if (std::ranges::find(computed[k], false) != computed[k].end())
        throw std::runtime_error("plamn step stages: " + name + "'s copy before every cluster's "
                                 + name);
    if (held_)
        return finish_(k);
    exchange_stage<opts>(model, level, static_cast<StepStage>(k), t, dt);
    exchanged[k] = true;
}

template<auto opts, typename Level>
void LevelStages<opts, Level>::check_done()
{
    for (std::size_t k = 0; k < n_step_stages; ++k)
    {
        if (exchanged[k])
            continue;
        if (held_ and std::ranges::find(computed[k], false) == computed[k].end())
            finish_(k);
        else
            throw std::runtime_error("plamn step stages: the step ended before "
                                     + std::string{step_stage_names[k]} + "'s copy");
    }
}

// the step's predicted and averaged fields the em at its start, ghosts too: the first cluster's
//  ghosts only the rest fills (not yet, lagging) stale but finite, as the margin assumes
template<auto opts>
void seed_lagged(auto& level)
{
    auto const copy = [&](auto const out, auto const get) {
        damn::amr::level_transform::on_regions<typename HybridModel<opts>::Patch_t>(
            level, [&](auto& patch) { return std::tie(get(out(patch)), get(patch.em)); },
            [] DAMN_ALL(double& o, double const in) { o = in; });
    };
    for (std::size_t i = 0; i < 3; ++i)
    {
        auto const B    = [i](auto& em) -> auto& { return em.B[i]; };
        auto const E    = [i](auto& em) -> auto& { return em.E[i]; };
        auto const pred = [](auto& patch) -> auto& { return patch.emPred; };
        auto const avg  = [](auto& patch) -> auto& { return patch.emAvg; };
        copy(pred, B);
        copy(pred, E);
        copy(avg, B);
        copy(avg, E);
    }
}

// fn(values, i) per border patch of the first cluster and summed field (IonPopBorderSum's): its
//  values, i their slot in lag's per patch and field buffers
template<auto opts>
void border_fields(HybridModel<opts>& model, auto& level, auto&& fn)
{
    auto& lag          = *level.lag;
    auto const& fields = model.resources.at("IonPopBorderSum");
    auto& ld           = level.data();
    for (auto* kept : {&lag.deposits, &lag.summed, &lag.redeposited})
        kept->resize(lag.border.size() * fields.size());
    for (std::size_t b = 0; b < lag.border.size(); ++b)
    {
        auto& patch = *ld.data[lag.border[b]];
        for (std::size_t f = 0; f < fields.size(); ++f)
        {
            auto const slice = patch.binding_.sets->slice(fields[f].src, patch.binding_.index);
            fn(std::span<double>{slice.data, slice.size}, b * fields.size() + f);
        }
    }
}

// the first cluster's border patches' summed fields and lag.deposits: stored (store: copied
//  there), else swapped
template<auto opts>
void swap_deposits(HybridModel<opts>& model, auto& level, bool const store)
{
    auto& kept = level.lag->deposits;
    border_fields<opts>(model, level, [&](std::span<double> values, std::size_t const i) {
        if (store)
            kept[i].assign(values.begin(), values.end());
        else
            std::swap_ranges(values.begin(), values.end(), kept[i].begin());
    });
}

// stage's copy (deposit2: the border sums) over lag.neighbours[graph] (swapped into the level's
//  links meanwhile)
template<auto opts>
void sum_over(HybridModel<opts>& model, auto& level, std::size_t const graph, StepStage const stage)
{
    // tiled fields: a sum lease adds the tiles' copies, so the patches summed already are leased
    //  as they are first (a name is leased once per operation): the first's but its border
    //  (holding deposits or their differences) in graphs 1 and 3, and the rest in graph 1
    auto const& lag = *level.lag;
    static thread_local std::vector<std::size_t> summed;
    static thread_local std::vector<std::string> names;
    summed.clear(), names.clear();
    for (auto const p : lag.patches[0])
        if (graph == 2 or std::ranges::find(lag.border, p) == lag.border.end())
            summed.push_back(p);
    if (graph == 1)
        summed.insert(summed.end(), lag.patches[1].begin(), lag.patches[1].end());
    for (auto const& r : model.resources.at("IonPopBorderSum"))
        names.push_back(r.dst);
    auto& ld = level.data();
    damn::amr::lease_patches(ld, summed, names, damn::amr::Lease::fill);
    try
    {
        over_graph(level, graph, [&] { exchange_stage<opts>(model, level, stage, 0., 0.); });
    }
    catch (...)
    {
        damn::amr::release_patches(ld, summed);
        throw;
    }
    damn::amr::release_patches(ld, summed); // released with the copy's, unless it never leased
}

void over_graph(auto& level, std::size_t const graph, auto&& fn)
{
    auto& slot = level.hierarchy.levels[level.ln].links.neighbours;
    auto& n    = level.lag->neighbours[graph];
    // graph 1's destinations the rest's, the others' the first cluster's
    auto const* const filled = &level.lag->patches[graph == 1 ? 1 : 0];
    auto const restore       = [&, was = level.filled] {
        std::swap(slot, n);
        level.filled = was;
    };
    std::swap(slot, n);
    level.filled = filled;
    try
    {
        fn();
    }
    catch (...)
    {
        restore();
        throw;
    }
    restore();
}

// stages [from, to) of cluster c (none here: the copies still), each's copy over the level's
//  neighbours, or over lag.neighbours[c] (swapped into the level's links meanwhile) but the last
//  if whole_last
template<auto opts>
void lagged_stages(HybridModel<opts>& model, auto& level, std::size_t const c,
                   std::size_t const from, std::size_t const to, double const t, double const dt,
                   bool const whole_last)
{
    auto& lag           = *level.lag;
    auto const& patches = lag.patches[c];
    for (std::size_t k = from; k < to; ++k)
    {
        auto const stage = static_cast<StepStage>(k);
        if (!patches.empty())
        {
            auto part         = level.cluster_of(patches);
            part.keep_leavers = c == 0 and lag.lag >= 4 and stage == StepStage::deposit2;
            compute_stage<opts>(model, part, stage, t, dt);
        }
        if (c == 0 and stage == StepStage::deposit2)
            swap_deposits<opts>(model, level, /*store=*/true);
        if (whole_last and k + 1 == to)
        {
            exchange_stage<opts>(model, level, stage, t, dt);
            continue;
        }
        over_graph(level, c, [&] { exchange_stage<opts>(model, level, stage, t, dt); });
    }
}

// the step's first stages in step (each cluster's, then the level's copy), the last lag ones the
//  first cluster's alone (copies between its patches), the rest's held back (finish_lagged)
template<auto opts>
void advance_lagged(HybridModel<opts>& model, auto& level, double const t, double const dt)
{
    {
        auto& lag = *level.lag;
        if (lag.pending or lag.run)
            throw std::logic_error("plamn advance_lagged: the last step's lagged stages not run");
        if (!lag.patches[0].empty())
        {
            auto part = level.cluster_of(lag.patches[0]);
            seed_lagged<opts>(part);
        }
        auto const in_step = n_step_stages - lag.lag;
        for (std::size_t k = 0; k < in_step; ++k)
        {
            auto const stage = static_cast<StepStage>(k);
            for (auto const& patches : lag.patches)
                if (!patches.empty())
                {
                    auto part = level.cluster_of(patches);
                    compute_stage<opts>(model, part, stage, t, dt);
                }
            exchange_stage<opts>(model, level, stage, t, dt);
        }
        lagged_stages<opts>(model, level, 0, in_step, n_step_stages, t, dt, false);
        lag.pending = std::array{t, dt};
        if (!level.executor) // held back until finish_lagged
            return;
        lag_chunks<opts>(level);
        LagChain<std::remove_cvref_t<decltype(level)>> chain{level, level.executor};
        lagged_chain<opts>(model, level, chain);
        lag.seconds.resize(chain.tasks); // before any task runs
        { // every rank's segment costs alike (the slowest's): their copies released alike
            std::vector<double> costs;
            for (auto const& segment : chain.segments)
                costs.push_back(segment.cost);
            damn::comm::all_reduce(std::span{costs}, damn::comm::Op::max);
            for (std::size_t k = 0; k < costs.size(); ++k)
                chain.segments[k].cost = costs[k];
        }
        lag.segments = std::move(chain.segments);
        lag.next     = 0;
        lag.run      = level.executor->submit(std::move(lag.segments[0].tasks));
        lag.pending.reset();
    }
}

// the rest's lagged stages (advance_lagged), their copies into the rest, the last over the level
//  (the first cluster's ghosts the rest's at last). Corrected (lag 2 to 4): what the first's
//  border read of the rest's before the rest made it, made good:
//  - lag 4: the rest's push, its leavers into the first gathered late; the first's border
//    redeposits, the differences from its deposits before the sums summed into the first
//  - lag 3, 4: the rest's deposits summed into the first (its border sums were the first's
//    only), the first's border's deposits before its sums the rest's sums' sources
//  - the moments redone where that changed them, the corrector's copy over the level, then ohm3
//    redone there (it read the rest's B ghosts before the rest made them, and those moments; it
//    overwrites E only)
//  Each step through chain: work(patches, fn) per patch list, main(fn) the copies
template<auto opts>
void lagged_chain(HybridModel<opts>& model, auto& level, auto& chain)
{
    auto& lag          = *level.lag;
    auto const [t, dt] = *lag.pending;
    auto const from    = n_step_stages - lag.lag;
    auto const compute = [&model, t, dt](StepStage const stage) {
        return
            [&model, stage, t, dt](auto& part) { compute_stage<opts>(model, part, stage, t, dt); };
    };
    auto constexpr rest = std::size_t{0}, border = std::size_t{1}, reached = std::size_t{2};
    auto constexpr none_graph = std::numeric_limits<std::size_t>::max(); // the level's
    auto const copy = [&model, &level, t, dt](std::size_t const graph, StepStage const stage) {
        return [&model, level, graph, stage, t, dt]() mutable {
            if (graph == none_graph)
                return exchange_stage<opts>(model, level, stage, t, dt);
            sum_over<opts>(model, level, graph, stage);
        };
    };
    if (lag.lag < 2 or lag.lag > 4)
    {
        for (std::size_t k = from; k < n_step_stages; ++k)
        {
            auto const stage = static_cast<StepStage>(k);
            chain.work(rest, compute(stage));
            chain.main(copy(k + 1 == n_step_stages ? none_graph : 1, stage));
        }
        return;
    }
    if (lag.lag == 4)
    {
        chain.work(rest, compute(StepStage::push2));
        chain.main(copy(2, StepStage::push2)); // into the first
        chain.main(copy(1, StepStage::push2)); // into the rest
        chain.main([&model, level]() mutable {
            auto& lag = *level.lag;
            if (!lag.patches[0].empty()) // the first's leavers gathered at last
                level.cluster_of(lag.patches[0]).per_patch([](auto& patch) {
                    for (auto& pop : patch.ions)
                        pop.patchGhostParticles().clear();
                });
            border_fields<opts>(model, level, [&](std::span<double> v, std::size_t const i) {
                lag.summed[i].assign(v.begin(), v.end());
            });
        });
        chain.work(border, compute(StepStage::deposit2));
        chain.main([&model, level]() mutable {
            auto& lag = *level.lag;
            border_fields<opts>(model, level, [&](std::span<double> v, std::size_t const i) {
                lag.redeposited[i].assign(v.begin(), v.end());
                for (std::size_t j = 0; j < v.size(); ++j)
                    v[j] -= lag.deposits[i][j];
            });
            sum_over<opts>(model, level, 3); // the differences, into the first
            border_fields<opts>(model, level, [&](std::span<double> v, std::size_t const i) {
                for (std::size_t j = 0; j < v.size(); ++j)
                    v[j] += lag.summed[i][j];
            });
            std::swap(lag.deposits, lag.redeposited); // the rest's sums' sources
        });
    }
    if (lag.lag >= 3)
    {
        chain.work(rest, compute(StepStage::deposit2));
        chain.main([&model, level]() mutable {
            sum_over<opts>(model, level, 2); // the rest's, unsummed yet, into the first
            swap_deposits<opts>(model, level, false);
            try
            {
                sum_over<opts>(model, level, 1); // into the rest
            }
            catch (...)
            {
                swap_deposits<opts>(model, level, false);
                throw;
            }
            swap_deposits<opts>(model, level, false);
        });
    }
    auto const redo = lag.lag == 4 ? reached : border;
    if (lag.lag >= 3)
        chain.work(redo, [](auto& part) { compute_moments<opts>(part); });
    chain.work(rest, compute(StepStage::corrector));
    chain.main(copy(none_graph, StepStage::corrector));
    chain.work(redo, compute(StepStage::ohm3));
    chain.work(rest, compute(StepStage::ohm3));
    chain.main(copy(none_graph, StepStage::ohm3));
}

// lagged_chain's steps: work(list, fn) fn on the patches of list (0 the rest's, 1 the first's
//  border, 2 reached), main(fn) fn on the main thread; with an executor a task graph (work: chunks
//  of the list's patches, quantum a task, in level.group, then a join; each step after the one
//  before), else run as they come
template<typename Level>
struct LagChain
{
    Level level;
    damn::core::Executor* executor = nullptr;
    std::vector<typename LagSteps<Level::dimension>::Segment> segments{};
    std::optional<damn::core::TaskGraph::Id> last{}; // in the open segment
    std::size_t tasks = 0; // chunk tasks so far (LagSteps::seconds' index)

    std::vector<std::size_t> const& patches(std::size_t const list) const
    {
        auto const& lag = *level.lag;
        return list == 0 ? lag.patches[1] : list == 1 ? lag.border : lag.reached;
    }
    auto& open()
    {
        if (segments.empty() or segments.back().copy)
        {
            segments.emplace_back();
            last.reset();
        }
        return segments.back().tasks;
    }
    void work(std::size_t const list, auto fn)
    {
        if (!executor)
        {
            if (!patches(list).empty())
            {
                auto part = level.cluster_of(patches(list));
                fn(part);
            }
            return;
        }
        auto& graph        = open();
        auto& lag          = *level.lag;
        auto const join    = graph.add([] {}, {.group = level.group});
        auto const& chunks = lag.chunks[list];
        for (std::size_t c = 0; c < chunks.size(); ++c)
        {
            auto const& chunk = chunks[c];
            auto const task   = tasks++;
            // the last step's seconds, else particles at a guessed rate (one unit a graph: the
            //  first lagged step all guessed, then all measured)
            auto const cost = task < lag.seconds.size() and lag.seconds[task] > 0
                                  ? lag.seconds[task]
                                  : lag.chunk_weight[list][c] * 1e-7;
            segments.back().cost += cost;
            auto const id = graph.add(
                [fn, level = level, &chunk, task]() mutable {
                    TaskScope const in{};
                    auto const t0 = std::chrono::steady_clock::now();
                    auto part     = level.cluster_of(chunk);
                    fn(part);
                    level.lag->seconds[task]
                        = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                              .count();
                },
                {.group = level.group, .cost = cost});
            if (last)
                graph.after(id, *last);
            graph.after(join, id);
        }
        if (chunks.empty() and last)
            graph.after(join, *last);
        last = join;
    }
    void main(auto fn)
    {
        if (!executor)
            return fn();
        std::ignore          = open();
        segments.back().copy = std::function<void()>{std::move(fn)};
    }
};

// level.lag's patch lists in chunks (LagChain), if not yet: quantum patches each, else by weight
//  (a patch's particles and cells) about lag.tasks chunks a list; each chunk's weight
template<auto opts>
void lag_chunks(auto& level)
{
    auto& lag = *level.lag;
    auto& ld  = level.data();
    for (std::size_t l = 0; l < 3; ++l)
    {
        auto& chunks = lag.chunks[l];
        if (!chunks.empty())
            continue;
        auto const& all = l == 0 ? lag.patches[1] : l == 1 ? lag.border : lag.reached;
        std::vector<double> weight(all.size());
        for (std::size_t k = 0; k < all.size(); ++k)
        {
            auto const i = all[k];
            weight[k]    = static_cast<double>(ld.patches[i].box.size());
            for (auto const& pop : ld.data[i]->ions)
                weight[k] += static_cast<double>(pop.domainParticles().size());
        }
        double const total  = std::accumulate(weight.begin(), weight.end(), 0.0);
        double const target = total / static_cast<double>(std::max<std::size_t>(lag.tasks, 1));
        auto& weights       = lag.chunk_weight[l];
        weights.clear();
        for (std::size_t k = 0; k < all.size();)
        {
            auto const from = k;
            double w        = 0;
            while (k < all.size()
                   and (lag.quantum ? k - from < lag.quantum : (k == from or w < target)))
                w += weight[k++];
            chunks.emplace_back(all.begin() + static_cast<std::ptrdiff_t>(from),
                                all.begin() + static_cast<std::ptrdiff_t>(k));
            weights.push_back(w);
        }
    }
}
} // namespace plamn::solver::hybrid::detail


namespace plamn::solver::hybrid
{
// the rest's held back stages (advance_lagged), with an executor up to n more segments: each's
//  tasks waited for, its copy, the next's tasks submitted. Called at the same points on every
//  rank (the copies in order)
template<auto opts>
void progress_lagged(auto&& level, std::size_t n)
{
    if (!level.lag)
        return;
    auto& lag = *level.lag;
    for (; n > 0 and lag.run; --n)
    {
        auto const run = std::move(*lag.run);
        lag.run.reset();
        level.executor->wait(run);
        auto& segment = lag.segments[lag.next++];
        if (segment.copy)
            segment.copy();
        if (lag.next < lag.segments.size())
            lag.run = level.executor->submit(std::move(lag.segments[lag.next].tasks));
    }
    if (!lag.run)
        lag.segments.clear();
}

// the rest's held back stages (advance_lagged): the segments left (an executor), else run now
//  (detail::lagged_chain)
template<auto opts>
void finish_lagged(HybridModel<opts>& model, auto&& level)
{
    if (!level.lag)
        return;
    auto& lag = *level.lag;
    if (lag.run)
        return progress_lagged<opts>(level, std::numeric_limits<std::size_t>::max());
    if (!lag.pending)
        return;
    detail::LagChain<std::remove_cvref_t<decltype(level)>> chain{level, nullptr};
    detail::lagged_chain<opts>(model, level, chain);
    lag.pending.reset();
}
} // namespace plamn::solver::hybrid


namespace plamn::solver::hybrid::detail
{
template<auto opts>
bool holds_stage_copies(auto const& level)
{
    return opts.alloc_mode == damn::AllocatorMode::CPU and level.number() == 0;
}

template<auto opts>
std::unique_ptr<damn::mpi::HeldCopy> held_stage_copy(HybridModel<opts>& model, auto& level,
                                                     StepStage const k)
{
    // lane 0 is the level's other copies'
    auto const lane = static_cast<damn::mpi::Lane>(1 + static_cast<std::size_t>(k));
    switch (k)
    {
        case StepStage::faraday1:
        case StepStage::faraday2:
            return level.held_copy(damn::amr::fill_ghosts, std::string{"EMPred_B"}, lane);
        case StepStage::ohm_average1:
        case StepStage::ohm_average2:
            return level.held_copy(damn::amr::fill_ghosts, std::string{"EMAvg_E"}, lane);
        case StepStage::push1:
        case StepStage::deposit2:
            return level.held_copy(damn::amr::sum_borders, std::string{"IonPopBorderSum"}, lane);
        case StepStage::push2:
            return level.held_copy(damn::amr::gather_leaving, model.particle_routes->gather_leaving,
                                   lane);
        case StepStage::corrector:
            return level.held_copy(damn::amr::fill_ghosts, std::string{"EM_B"}, lane);
        case StepStage::ohm3:
            return level.held_copy(damn::amr::fill_ghosts, std::string{"EM_E"}, lane);
    }
    throw std::logic_error("plamn held_stage_copy: no stage");
}
} // namespace plamn::solver::hybrid::detail


namespace plamn::solver
{
// a hybrid level's step: its stages (hybrid/stages.hpp) in order, each per cluster then its copy
//  (HybridLevel::clusters), else on the level; level.driver: run by it
template<auto opts>
void advance(HybridModel<opts>& model, auto&& level, double const t, double const dt)
{
    namespace h = hybrid;
    namespace d = hybrid::detail;
    if (level.driver)
    {
        d::LevelStages<opts, std::remove_cvref_t<decltype(level)>> stages{model, level, t, dt};
        level.driver->drive(stages);
        stages.check_done();
        return;
    }
    if (level.lag)
        return d::advance_lagged<opts>(model, level, t, dt);
    for (std::size_t k = 0; k < h::n_step_stages; ++k)
    {
        auto const stage = static_cast<h::StepStage>(k);
        if (!level.clusters)
            d::level_stage<opts>(model, level, stage, t, dt);
        else
        {
            h::each_cluster(level,
                            [&](auto& part) { d::compute_stage<opts>(model, part, stage, t, dt); });
            d::exchange_stage<opts>(model, level, stage, t, dt);
        }
        DAMN_SUPER_DEBUG_DO(level.sums(h::step_stage_names[k].data(), t);)
    }
}
} // namespace plamn::solver

#endif // PLAMN_SOLVER_HYBRID_ADVANCE_HPP
