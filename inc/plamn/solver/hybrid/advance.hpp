#ifndef PLAMN_SOLVER_HYBRID_ADVANCE_HPP
#define PLAMN_SOLVER_HYBRID_ADVANCE_HPP

// a hybrid level's step, and the steps that initialize and regrid a level
//  reuses: doc/solver/hybrid/advance.md

#include "plamn/core/data/electrons/electrons.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/numerics/ampere/ampere_transformer.hpp"
#include "plamn/core/numerics/faraday/faraday_transformer.hpp"
#include "plamn/core/numerics/ohm/ohm_transformer.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"

#include "plamn/models/level_transform.hpp"

#include "plamn/solver/hybrid/electron/closures.hpp"
#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/hybrid/moments.hpp"

#include "plamn/simulator/level_accessor.hpp"

#include "damn/amr/copy_dao.hpp"
#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/work_graph.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/mpi/scope_timing.hpp"

#include "mkn/kul/env.hpp"
#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <cstddef>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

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

namespace detail
{
    // J = curl B on every tile of the level, from its sets' layouts (models::level_transform:
    //  one launch on the device)
    template<auto electromag, auto opts>
    void ampere_level(auto& level)
    {
        models::level_transform::on_level<typename HybridModel<opts>::Patch_t>(
            core::HybridAmpereTransformer{}, level,
            [](auto& patch) { return std::tie((patch.*electromag).B, patch.J); });
    }
    // the electrons' Ve on every tile of the level, from its sets' layouts (their Pe: the
    //  model's closure, pressure_level)
    template<auto opts>
    void electrons_level(auto& level)
    {
        models::level_transform::on_level<typename HybridModel<opts>::Patch_t>(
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
        models::level_transform::on_level<typename HybridModel<opts>::Patch_t>(
            core::FaradayTransformer{dt}, level,
            [&](auto& patch) { return std::tie(patch.em.B, E_of(patch), (patch.*B_to).B); });
    }

    // E from Ohm's law on every tile of the level, from its sets' layouts
    template<auto electromag, auto opts>
    void ohm_level(HybridModel<opts> const& model, auto& level)
    {
        models::level_transform::on_level<typename HybridModel<opts>::Patch_t>(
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

namespace detail
{
    // emAvg = average(em, emPred), over the level's regions component by component
    template<auto opts>
    void average_electromag(auto& level)
    {
        auto const average = [&](auto const get) {
            models::level_transform::on_regions<typename HybridModel<opts>::Patch_t>(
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
} // namespace detail

template<auto opts>
void average(auto& level, double const t, double const dt)
{
    DAMN_LOG_SCOPE(1, "Simulator::average_");
    each_cluster(level, [](auto& part) { detail::average_electromag<opts>(part); });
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
            level.per_patch_threaded(
                [](auto& patch) {
                    for (auto& pop : patch.ions)
                        pop.patchGhostParticles().clear();
                    hybrid::detail::deposit_patch<opts, core::ParticleType::Domain>(patch);
                },
                "deposit_domains");
        else
        {
            level.per_patch([](auto& patch) {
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

    // host memory, per patch movers: a patch's deposits (domain if domains, its level ghosts) in
    //  one task, then the border sums, in flight while the patches run in the level's work mode;
    //  per patch the same deposits in the same order: the same moments either way
    template<auto opts>
    void deposit_and_sum_per_patch(auto& level, double const t, bool const domains)
    {
        DAMN_LOG_SCOPE(1, "Simulator::fill_ion_borders_"); // with the deposits
        bool const ghosts  = level.number() != 0;
        double const alpha = ghosts ? level_ghost_alpha(level, t) : 0.;
        auto const deposit = [&](auto& patch) {
            if (domains)
            {
                for (auto& pop : patch.ions)
                    pop.patchGhostParticles().clear();
                hybrid::detail::deposit_patch<opts, core::ParticleType::Domain>(patch);
            }
            if (ghosts)
                hybrid::detail::deposit_patch<opts, core::ParticleType::LevelGhost>(patch, alpha);
        };
        if (!level.clusters)
            return level.per_patch_then_copy(deposit, damn::amr::sum_borders, "IonPopBorderSum",
                                             "deposit_and_sum");
        each_cluster(level,
                     [&](auto& part) { part.per_patch_threaded(deposit, "deposit_and_sum"); });
        level.copy(damn::amr::sum_borders, "IonPopBorderSum");
    }
} // namespace detail


namespace detail
{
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
        using Accessor_t  = simulator::LevelAccessor<LevelData_t, Patch_t, &Patch_t::emAvg>;
        using Mover_t     = core::ParticlesSynchronisedMover<Patch_t::mover_spec, Accessor_t>;
        if constexpr (!Mover_t::settles)
            return {};
        else
        {
            Accessor_t accessor{level.data()};
            auto run            = Mover_t{accessor}.settler(); // the push's graph: this thread's
            std::size_t const T = damn::core::GraphWorkers::INSTANCE().all();
            static std::size_t const wanted = mkn::kul::env::get_as<std::size_t>(
                "PLAMN_SETTLE_THREADS", std::numeric_limits<std::size_t>::max());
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
} // namespace detail

template<auto opts>
void move_ions(HybridModel<opts>& model, auto& level, double const t, double const dt,
               core::UpdaterMode const mode)
{
    using Patch_t = HybridModel<opts>::Patch_t;
    DAMN_LOG_SCOPE(1, "Simulator::move_ions");
    // every particle deposited once, by the patch owning its cell (the domain_only predictor
    //  deposits its pushed copies in the updater)
    bool const exchange = mode != core::UpdaterMode::domain_only;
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
        {
            auto const push = [&](auto& patch) {
                simulator::PatchAccessor<Patch_t, &Patch_t::emAvg> accessor{patch};
                move(accessor, core::OnePatchBoxings{*patch.boxing});
            };
            if (exchange and !level.clusters) // a patch's leavers sent once it is pushed
                level.per_patch_then_copy(push, damn::amr::gather_leaving,
                                          model.particle_routes->gather_leaving, "push");
            else
            {
                each_cluster(level, [&](auto& part) { part.per_patch_threaded(push, "push"); });
                if (exchange)
                    level.copy(damn::amr::gather_leaving, model.particle_routes->gather_leaving);
            }
        }
        else
        { // the level's (cluster's) patches at once, each with its boxing by patch id
            auto& data        = level.data();
            using LevelData_t = HybridModel<opts>::LevelData_t;
            using Accessor_t  = simulator::LevelAccessor<LevelData_t, Patch_t, &Patch_t::emAvg>;
            // the level's patches' boxings (and their device box lists), kept per decomposition
            auto& boxings = model.level_boxings[static_cast<int>(level.number())];
            if (boxings.generation != level.generation())
            {
                Accessor_t all{data};
                boxings.rebuild(level.generation(), all, data);
            }
            each_cluster(level, [&](auto& part) {
                if constexpr (opts.alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
                    if (part.only) // the device box lists are in the level's order
                        throw std::runtime_error("plamn move_ions: no clusters on the device yet");
                Accessor_t accessor{data, part.only};
                move(accessor, boxings);
            });
        }
    }
    if constexpr (Patch_t::per_patch_mover and opts.alloc_mode == damn::AllocatorMode::CPU)
        detail::deposit_and_sum_per_patch<opts>(level, t + dt, exchange);
    else
    {
        std::future<void> settled;                    // the settle on its own thread, if it is
        std::optional<damn::core::WorkersScope> rest; //  meanwhile, this thread's graph threads
        if (exchange)
        {
            if constexpr (!Patch_t::per_patch_mover)
            {
                DAMN_LOG_SCOPE(2, "Simulator::move_ions::gather_leaving");
                level.copy(damn::amr::gather_leaving, model.particle_routes->gather_leaving);
            }
            DAMN_LOG_SCOPE(2, "Simulator::move_ions::deposit_domain");
            each_cluster(level, [](auto& part) { detail::deposit_domains<opts>(part); });
        }
        {
            DAMN_LOG_SCOPE(2, "Simulator::move_ions::deposit_level_ghosts");
            each_cluster(level, [&](auto& part) { deposit_level_ghosts<opts>(part, t + dt); });
        }
        // the deposits done (they read the halos), the settle beside the border sums
        if constexpr (!Patch_t::per_patch_mover)
            if (exchange)
                settled = detail::settle<opts>(level, rest);

        // then the border sums: every patch's copy of a node the same
        fill_ion_borders(level);
        if (settled.valid()) // every particle in its tile before anything reads them
        {
            DAMN_LOG_SCOPE(2, "Simulator::move_ions::settled");
            settled.get();
        }
        rest.reset();
    }
    each_cluster(level, [](auto& part) { compute_moments<opts>(part); });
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
        each_cluster(level, [&](auto& part) { faraday_level<B_to, opts>(part, E_of, dt); });
    }
    level.fill_magnetic_ghosts(key, t + dt);
    each_cluster(level, [&](auto& part) { ampere_ohm<B_to>(model, part, {stage, t, dt}); });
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
