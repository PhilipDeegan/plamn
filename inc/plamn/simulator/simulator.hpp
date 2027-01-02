#ifndef PLAMN_SIMULATOR_SIMULATOR_HPP
#define PLAMN_SIMULATOR_SIMULATOR_HPP

// Simulator: pyphare's simulator interface (times, initialize/advance) over damn, from an
//  input::Simulation (a dict's: input::from_dict); the models, levels, initialization and the
//  advance's steps: doc/simulator/simulator.md

// a high level header: the types it names by their headers, not iwyu's forward declarations
// IWYU pragma: no_forward_declare damn::amr::Decompose
// IWYU pragma: no_forward_declare damn::amr::Level
// IWYU pragma: no_forward_declare damn::core::Point
// IWYU pragma: no_forward_declare plamn::core::ExternalField
// IWYU pragma: no_forward_declare damn::amr::LevelPair
// IWYU pragma: no_forward_declare damn::amr::LevelRegion
// IWYU pragma: no_forward_declare damn::amr::RegridGhosts
// IWYU pragma: no_forward_declare plamn::simulator::coupling::LevelEdge
// IWYU pragma: no_forward_declare damn::amr::Step

#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/models/external_field.hpp"

#include "plamn/amr/split/split.hpp" // IWYU pragma: keep (the Splitter specializations)
#include "plamn/amr/tagging.hpp"

#include "plamn/solver/fully_kinetic/level.hpp"
#include "plamn/solver/hybrid/level.hpp"
#include "plamn/solver/levels.hpp"
#include "plamn/solver/mhd/level.hpp"
#include "plamn/solver/models.hpp"
#include "plamn/solver/work_mode.hpp"
#include "plamn/solver/work_timeline.hpp"

#include "plamn/input/log.hpp"
#include "plamn/input/regrid.hpp"
#include "plamn/input/simulation.hpp"
#include "plamn/load_balancer/load_balancer.hpp"
#include "plamn/load_balancer/record.hpp"
#include "plamn/restarts/restarts.hpp"
#include "plamn/timestepper/timestepper.hpp"

#include "plamn/simulator/coupling.hpp"
#include "plamn/simulator/coupling_spec.hpp"
#include "plamn/simulator/decoupling.hpp"
#include "plamn/simulator/work_mode.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/clustering.hpp"
#include "damn/amr/decompose.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/level_field.hpp"
#include "damn/amr/regrid.hpp"
#include "damn/amr/stepper.hpp"
#include "damn/amr/time_refinement.hpp"
#include "damn/comm/comm.hpp"
#include "damn/comm/gather.hpp"
#include "damn/comm/reduce.hpp"
#include "damn/core/data/tiles/tile_set_overlaps.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/logger.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace damn::amr
{
struct Coupling;
} // namespace damn::amr
namespace damn::core
{
class Executor;
struct FanOutTo;
} // namespace damn::core
namespace plamn::solver::hybrid
{
struct StageDriver;
} // namespace plamn::solver::hybrid



namespace plamn
{
// std::cout's file as the input's log asks (doc/simulator/simulator.md): none for cli
//  collective with ranks, whatever the log: the ranks agree on it, and every rank throws if one
//  cannot open its file (one rank throwing alone would leave the others in collectives)
MKN_KUL_FN_SIG_RET inline std::unique_ptr<std::ofstream> rank_log_file(input::Log const log)
{
    bool const ranks = damn::comm::initialized() and damn::comm::size() > 1;
    if (ranks)
    {
        auto const mode = static_cast<int>(log);
        if (damn::comm::min(mode) != damn::comm::max(mode))
            throw std::runtime_error("plamn: the ranks' simulation/log differ");
    }
    if (log == input::Log::null)
        return std::make_unique<std::ofstream>("/dev/null");
    if (log == input::Log::rank_files)
    { // .log made here, not only by plamn's Python: a C++ input logs to it too
        int const rank = damn::comm::initialized() ? damn::comm::rank() : 0;
        std::error_code ec; // every rank's: another may have made it first
        std::filesystem::create_directories(".log", ec);
        auto const path       = ".log/" + std::to_string(rank) + ".out";
        auto file             = std::make_unique<std::ofstream>(path);
        bool const opened     = file->is_open();
        bool const all_opened = ranks ? damn::comm::all(opened) : opened;
        if (!all_opened)
            throw std::runtime_error(opened ? "plamn: another rank's log cannot be opened"
                                            : "plamn: the rank log " + path + " cannot be opened");
        return file;
    }
    return nullptr;
}

template<auto opts>
class Simulator
{
public:
    auto static constexpr options = opts;

    std::size_t static constexpr dimension     = opts.dimension;
    std::size_t static constexpr interp_order  = opts.interp_order;
    std::size_t static constexpr nbRefinedPart = opts.nbRefinedPart;

    // model free: a model's types are named only where the build enables it
    using Models_t = solver::Models<opts>;
    using Box_t    = damn::core::Box<int, dimension>;

    // input: the whole simulation, kept (patches keep references into it) and checked by the
    //  setup. A dict's: input::from_dict(dict, dimension, !Models_t::hybrid_on)
    explicit Simulator(input::Simulation input)
        : input_{std::move(input)}
    {
        setup_();
    }

    Simulator(Simulator const&)            = delete;
    Simulator& operator=(Simulator const&) = delete;

    // writes the scope timer files if timing (collective: every rank's simulator goes together)
    ~Simulator();

    // PLAMN_SCOPE_TIMING=1 at setup: a file per rank, written when the simulator goes
    inline static std::string const timings_prefix = ".phare/timings/rank.";

    MKN_KUL_FN_SIG_RET double startTime() { return stepper_.time().start; }
    MKN_KUL_FN_SIG_RET double endTime() { return stepper_.spec().final_time; }
    MKN_KUL_FN_SIG_RET double timeStep() { return stepper_.time().dt; }
    MKN_KUL_FN_SIG_RET double currentTime() { return stepper_.time().t; }
    // a constant dt: steps counted (after time_step_nbr of them t is the final time give or take
    //  the rounding of their sum); an adaptive dt's last step lands on the final time exactly
    MKN_KUL_FN_SIG_RET bool finished() { return stepper_.finished(); }

    void initialize();

    // the initialization in phases, level by level (doc/simulator/initialization.md): a level
    //  made, then its fields, its particles and its moments, each from the user's functions or
    //  from the coarser level (refined from a hybrid one, from an MHD one's state); a level once
    //  the one under it has its moments, finish_init after the last. initialize() runs them all
    enum class InitFrom : std::uint8_t { functions, coarser };
    void make_level(std::size_t ln, std::vector<Box_t> const& boxes);
    void init_fields(std::size_t ln, InitFrom from);
    void init_particles(std::size_t ln, InitFrom from);
    void init_moments(std::size_t ln);
    void finish_init();
    // a failed attempt's levels and phases dropped, to begin again from level 0 (initialize()
    //  does it itself); throws once initialized
    void reset_init();
    // level ln's phases done (0 to 4: made, fields, particles, moments) while initializing
    MKN_KUL_FN_SIG_RET std::uint8_t init_phase(std::size_t const ln) const
    {
        return ln < init_phases_.size() ? init_phases_[ln] : 0;
    }
    MKN_KUL_FN_SIG_RET bool initialized() const { return isInitialized_; }

    double advance();
    // advance() with the stepper's ops wrapped: wrap(ops) gives the ops the stepper calls, which
    //  run ops' own when and as they choose (python's step hooks: doc/simulator/step_hooks.md)
    double advance(auto&& wrap);
    // level ln's local patches in clusters (simulation/clusters): per cluster its patch indices,
    //  in the order of their first patch (coupling: the coupled one first)
    MKN_KUL_FN_SIG_RET std::vector<std::vector<std::size_t>> clusters(std::size_t ln);
    // per cluster of clusters(ln): 1 if a patch of it is in the cells level ln + 1 reads (its
    //  boxes coarsened, grown by the coupling band: damn::amr::coupled_region), else 0 (none
    //  finer: all 0)
    MKN_KUL_FN_SIG_RET std::vector<std::uint8_t> coupled(std::size_t ln);
    bool dump_restarts(double timestamp, double timestep);
    // at the end of level ln's substeps (at their end time t) that are not a level 0 step's end:
    //  the finest after advancing, coarser ones after their synchronization (fine dumps:
    //  simulator/diagnostics.hpp)
    std::function<void(std::size_t ln, double t)> on_substep_end;

    // compute is collective when the quantity sums borders
    MKN_KUL_FN_SIG_RET bool is_computed(std::string const& key) const;
    void compute(std::size_t ln, std::string const& key);
    MKN_KUL_FN_SIG_RET auto computed(auto& patch,
                                     std::string const& key); // the hybrid model's grids

    std::vector<int> const& domainBox() const { return domainBox_; }
    std::vector<double> const& cellWidth() const { return cellWidth_; }
    std::size_t interporder() const { return interp_order; }

    MKN_KUL_FN_SIG_RET std::string to_str() const;

    MKN_KUL_FN_SIG_RET auto& hierarchy() const { return hierarchy_.boxes; }
    MKN_KUL_FN_SIG_RET auto& models() { return models_; }
    MKN_KUL_FN_SIG_RET input::Simulation const& input() const { return input_; }
    MKN_KUL_FN_SIG_RET auto& level(std::size_t const ln = 0) { return data_(ln); }
    MKN_KUL_FN_SIG_RET std::size_t n_levels() const { return hierarchy_.levels.size(); }
    // level ln's substeps' dts in the last advance (tests: their count follows its stable dt)
    MKN_KUL_FN_SIG_RET std::vector<double> substep_dts(std::size_t const ln) const
    {
        auto const& substeps = stepper_.time().substeps;
        return ln < substeps.size() ? substeps[ln] : std::vector<double>{};
    }

    // a field resource's values on the domain nodes of every local patch of level ln, patch by
    // patch
    MKN_KUL_FN_SIG_RET std::vector<double> domain_values(std::string const& name,
                                                         std::size_t const ln = 0);

    // domain particles of every population of every local patch of level ln
    MKN_KUL_FN_SIG_RET std::size_t particle_count(std::size_t const ln = 0)
    {
        std::size_t n = 0;
        if constexpr (Models_t::fk_on)
            fk_level_(ln).per_patch([&](auto& patch) {
                patch.for_each_species([&](auto& species) {
                    for (auto& pop : species.populations)
                        n += real_particles_(pop.domainParticles());
                });
            });
        else
            hybrid_level_(ln).per_patch([&](auto& patch) {
                for (auto& pop : patch.ions)
                    n += real_particles_(pop.domainParticles());
            });
        return n;
    }

    // per level its fields (count, bytes of their values, bytes allocated) and its particle arrays
    //  per kind (particles, their bytes, bytes allocated: gaps and spare capacity), as paths
    //  "hier/level<n>/fields", "hier/level<n>/particles/<kind>"; then "allocated/<type>": every
    //  damn allocation live (damn::AllocatedBytes), the hierarchy's and scratch; then
    //  "measured/rss" (the process's resident bytes) and "measured/device" (a GPU's bytes in use,
    //  of its total), to check the counts by
    using MemoryRow = std::tuple<std::string, std::size_t, std::size_t, std::size_t>;
    MKN_KUL_FN_SIG_RET std::vector<MemoryRow> memory();

    // an array's particles: chunked arrays' without their gaps (weight 0)
    MKN_KUL_FN_SIG_RET static std::size_t real_particles_(auto const& particles)
    {
        return core::particle_count(particles);
    }

    MKN_KUL_FN_SIG_RET int rank() const { return hierarchy_.rank; }
    MKN_KUL_FN_SIG_RET int ranks() const { return hierarchy_.n_ranks; }

    // over every rank (collective)
    MKN_KUL_FN_SIG_RET std::size_t total_particle_count(std::size_t const ln = 0)
    {
        auto const per_rank = particle_counts_per_rank(ln);
        return std::accumulate(per_rank.begin(), per_rank.end(), std::size_t{0});
    }

    // particle_count of every rank, on every rank (collective)
    MKN_KUL_FN_SIG_RET std::vector<std::size_t> particle_counts_per_rank(std::size_t const ln = 0)
    {
        if (hierarchy_.n_ranks == 1)
            return {particle_count(ln)};
        return damn::comm::all_gather(particle_count(ln));
    }

    // domain_values of every patch of level ln, in level order, on every rank (collective)
    MKN_KUL_FN_SIG_RET std::vector<double> all_domain_values(std::string const& name,
                                                             std::size_t const ln = 0);
    // every rank's domain values of level ln, one per point (a point patches share once), in
    //  point order: the same for any decomposition (collective)
    MKN_KUL_FN_SIG_RET std::vector<double> level_values(std::string const& name,
                                                        std::size_t ln = 0);
    // level ln's values as disjoint boxes and their values, every rank's: damn/amr/level_field.hpp
    //  (collective)
    using LevelField = damn::amr::LevelField<dimension>;
    MKN_KUL_FN_SIG_RET LevelField level_field(std::string const& name, std::size_t ln = 0);

    // per level: mass, momentum x y z, energy over its cells the next level does not cover, every
    //  rank's (collective): simulator_budget.hpp
    MKN_KUL_FN_SIG_RET std::vector<std::array<double, 5>> composite_totals();
    MKN_KUL_FN_SIG_RET auto const& coupling_spec() const { return coupling_spec_; }

    // on rank 0 ("" elsewhere, collective): per level
    //  lvl:<n> (<patches>,<cells>,<patch ghost cells>,<level ghost cells>) parts(<particles>),
    //  then tot:<particles>; ghost cells within field_ghost_width of a patch, patch ghosts where
    //  a neighbour (or a periodic image) has them
    MKN_KUL_FN_SIG_RET std::string summary();

    // level ln's substeps in its coarser level's step (damn::amr::cartesian::time_ratio): r^2 where
    // whistlers
    //  are (dt ~ dx^2), r between MHD levels without Hall; the input's time_ratio overrides it
    //  for experiments on the fine levels' ghosts' time interpolation
    MKN_KUL_FN_SIG_RET int time_ratio(std::size_t const ln = 1) const
    {
        return damn::amr::cartesian::time_ratio(hierarchy_, ln);
    }

private:
    // the stepper's ops: the levels' work (doc/amr/stepper.md in damn)
    struct StepOps
    {
        Simulator& self;
        // level ln's stable dt bound over the ranks
        double bound(std::size_t ln)
        {
            auto const local = self.level_bound_(ln, self.cfl_);
            return self.hierarchy_.n_ranks > 1 ? damn::comm::min(local) : local;
        }
        void advance(int ln, damn::amr::Step const& step)
        {
            self.step_started_(static_cast<std::size_t>(ln));
            self.advance_level_(ln, step);
            if (ln > 0) // the same point on every rank
                self.progress_lagged_(static_cast<std::size_t>(ln - 1));
        }
        // a hybrid level's step with its stages run by driver (solver::hybrid::StageDriver)
        void advance(int ln, damn::amr::Step const& step, solver::hybrid::StageDriver& driver)
        {
            self.stage_driver_ = &driver;
            try
            {
                self.advance_level_(ln, step);
            }
            catch (...)
            {
                self.stage_driver_ = nullptr;
                throw;
            }
            self.stage_driver_ = nullptr;
        }
        void prepare_step(int ln, double t)
        {
            solver::TimelinePhase const in{&self.timeline_, std::size_t(ln), "level",
                                           "prepare_step"};
            self.prepare_step_(ln, t);
        }
        void first_step(int ln, double t, double ct, double cdt)
        {
            solver::TimelinePhase const in{&self.timeline_, std::size_t(ln), "level", "first_step"};
            self.first_step_(ln, t, ct, cdt);
        }
        void last_step(int ln)
        {
            solver::TimelinePhase const in{&self.timeline_, std::size_t(ln), "level", "last_step"};
            self.last_step_(ln);
        }
        void synchronize(int ln, double t)
        {
            solver::TimelinePhase const in{&self.timeline_, std::size_t(ln), "level",
                                           "synchronize"};
            self.finish_lagged_(static_cast<std::size_t>(ln - 1));
            self.synchronize_(ln, t);
            DAMN_SUPER_DEBUG_DO(self.debug_regrid_(ln, t);)
        }
        void after_step(int ln, double t, bool last)
        {
            self.finish_lagged_(static_cast<std::size_t>(ln)); // no finer level stepped
            self.finer_step_done_(static_cast<std::size_t>(ln));
            self.retune_lag_(static_cast<std::size_t>(ln));
            solver::TimelinePhase const in{&self.timeline_, std::size_t(ln), "level", "after_step"};
            self.after_step_(ln, t, last);
        }
    };

    void setup_();
    void setup_hybrid_();  // the hybrid model's ohm, populations, resources, computed quantities
    void setup_fk_();      // the fully kinetic model: its input, species, resources, routes
    void initialize_fk_(); // its level 0 from the functions (or a restart's levels)
    void initialize_hybrid_(); // every level hybrid
    void initialize_mhd_();    // MHD levels: level 0 from the functions, the finer refined
    // an MHD level from the coarser one: the advanced state refined (B divergence free), its
    //  ghosts
    void initialize_refined_mhd_(std::size_t ln, double t);
    // a refined level of whichever model owns it, from the level under it
    void initialize_refined_(std::size_t ln, double t);
    // the phases' work at t (over an MHD level: B from its state, the particles spawned from its
    //  primitives, E from Ohm's law: simulator/coupling.hpp)
    void init_fields_(std::size_t ln, InitFrom from, double t);
    void init_particles_(std::size_t ln, InitFrom from);
    void init_moments_(std::size_t ln, double t);
    void init_phase_(std::size_t ln, std::uint8_t phase); // the order checked (recorded after)
    void finish_init_();
    // per level of the initial hierarchy: the phases done (made, fields, particles, moments), and
    //  where its fields came from (from the functions: E from Ohm's law)
    std::vector<std::uint8_t> init_phases_;
    std::vector<InitFrom> fields_from_;
    // the MHD level ln - 1's primitives now into hybrid level ln's scratch: its level ghosts, and
    //  its interior too if asked
    void mhd_prims_over_(std::size_t ln, bool interior);
    // hybrid level ln's primitives from MHD kept as the level ghost moments' old ones: at a
    //  coarser step's start, and where no step is behind them (initialization, a regrid)
    void keep_mhd_prims_old_(std::size_t ln);
    // the coupling's sync: hybrid level ln's state onto the MHD level ln - 1's cells under it
    void sync_to_mhd_(std::size_t ln, double t);
    // the reflux: hybrid level ln's flux sums and E sum as the MHD level ln - 1's step's, its
    //  step redone with them
    void reflux_to_mhd_(std::size_t ln, double t);
    // hybrid level ln over MHD's synchronization: the feedback its spec picks, the MHD level's
    //  share of its own coarser level's reflux
    void synchronize_over_mhd_(std::size_t ln, double t);
    // hybrid level ln (over MHD)'s fluxes now (t) into its reflux sums, coef times
    void accumulate_reflux_(std::size_t ln, double t, double coef);
    // hybrid level ln's momentum tensor at t, its level ghosts' between their coarser step's
    //  start and end
    void coupling_tensor_(std::size_t ln, double t);
    // fn(fields, outs, cells) per patch of hybrid level ln: the coupling's inputs
    //  (coupling::HybridFields) and outputs (by name, written back) by AMR index, tiled fields'
    //  on leased untiled temporaries
    void with_hybrid_fields_(std::size_t ln, std::vector<std::string> const& outputs, auto&& fn);
    // hybrid level ln's level ghost particles (old or new) spawned from the scratch primitives,
    //  each kept by its cell's owner
    void spawn_level_ghosts_(std::size_t ln, bool new_ghosts, std::uint64_t salt);
    // MHD state s's level ghosts from the coarser level at t: rho, rhoV, Etot, B refined from the
    //  coarser level's old and advanced states, linear in time, B made
    //  divergence free



    void write_restart_(std::string const& dir);
    void load_restart_();
    void rebuild_after_load_();
    void restart_loaded_over_mhd_(std::size_t ln);
    // a hybrid level over MHD at a coarse step's end, from MHD's state: its primitives over the
    //  level (the level ghost moments') and the level ghosts (old, and the pushed ones), spawned
    //  with salt as the step's new ones were: after a restart, or a feedback that changed MHD
    void level_ghosts_over_mhd_(std::size_t ln, std::uint64_t salt);
    restarts::Restarts restarts_; // where they go, when they are due, the one to load

    // the models and the levels each owns (their levels' patch data)
    solver::Models<opts> models_;
    simulator::coupling::Spec coupling_spec_; // the MHD -> hybrid boundary's feedback
    // the hybrid level over MHD's border, its feedback's Area::boundary (each coarser step's)
    std::optional<simulator::coupling::LevelEdge<dimension>> coupling_edge_;
    // level ln's patch data (made if new)
    MKN_KUL_FN_SIG_RET auto& data_(std::size_t const ln)
    {
        return models_.hybrid.levels[static_cast<int>(ln)];
    }
    // hybrid(the hybrid model) or mhd(the MHD model, its level), whichever owns level ln
    void step_model_(std::size_t ln, auto&& hybrid, auto&& mhd);

    // composite_totals' parts: a model's level, its uncovered cells' sums into totals
    double field_total_(auto& ld, std::string const& name, auto const& uncovered, auto&& of);
    void composite_totals_(auto& ld, auto const& uncovered, double dV,
                           std::array<double, 5>& totals)
        requires(!requires { ld.data[0]->ions; });
    void composite_totals_(auto& ld, auto const& uncovered, double dV,
                           std::array<double, 5>& totals)
        requires(requires { ld.data[0]->ions; });

    void rebalance_(double t); // level 0 onto new owners, then each finer level
    // decoupling_ for damn::amr::Decompose: band < 0 given the model's (field ghost width + 1)
    MKN_KUL_FN_SIG_RET damn::amr::Coupling coupling_() const;
    // a line of the decomposition log (load_balancer::record), once initialized: the
    //  initialization's regrids are its "init" line
    void record_decomposition_(std::string const& event, double const t, bool const always = false)
    {
        if (isInitialized_)
            load_balancer::record(lb_, hierarchy_, models_,
                                  {.event      = event,
                                   .t          = t,
                                   .step       = stepper_.time().steps,
                                   .always     = always,
                                   .cell_width = cellWidth_});
    }

    void register_resources_();
    // the MHD states' (conservative) and E's resources: MHDState_<s>, MHD_E, MHD_B (state 0's B)
    void register_mhd_resources_();
    // level ln's patches from its boxes (that level's cells): chopped into the largest patch
    //  size, partitioned along the Hilbert curve by the particles they will hold
    MKN_KUL_FN_SIG_RET damn::amr::Level<dimension> level_of_(int const ln,
                                                             std::vector<Box_t> const& boxes)
    {
        return damn::amr::decompose_level(hierarchy_.boxes, static_cast<std::size_t>(ln), boxes,
                                          shape_.planned,
                                          [&] { return decompose_in_(lb_.spec.partition); });
    }
    // damn::amr::decompose's settings: this run's topology, patch size, spill, its weights (the
    //  particles a patch will hold, or holds; MHD levels: cells), `partition`
    MKN_KUL_FN_SIG_RET damn::amr::Decompose<dimension> decompose_in_(std::string const& partition);
    // every level known (tagged: pretag, tag_boxes; the refinement boxes when decoupled) and a
    //  partition (or decoupling) that needs them all: decomposed together into shape_.planned
    //  before any level is made
    void plan_known_(std::optional<std::vector<std::vector<Box_t>>> const& tagged);
    void make_level_(int ln, std::vector<Box_t> const& boxes);
    // after a regrid / rebalance, finest down to lowest: from their populations, coarsened from
    //  the finer level; t: the regrid's, for a level inside its coarser level's step (its level
    //  ghosts' moments interpolated in time), none: every level at the same time
    void rebuild_moments_(int lowest, int highest = std::numeric_limits<int>::max(),
                          std::optional<double> t = std::nullopt);
    // what making a level's patches reads (solver/levels.hpp)
    MKN_KUL_FN_SIG_RET solver::LevelMaker<opts> maker_()
    {
        return {.hierarchy              = hierarchy_,
                .shape                  = shape_,
                .models                 = models_,
                .sim                    = input_,
                .syncs                  = simulator::coupling::syncs(coupling_spec_),
                .refluxes               = simulator::coupling::refluxes(coupling_spec_),
                .external_field         = external_field_.has_value(),
                .external_field_in_time = external_field_ and external_field_->depends_on_time()};
    }
    // the boxes of level ln + 1 from level ln's tagged cells (collective)
    // level ln's tagged cells on this rank's patches (level ln's index space), clustered into
    //  level ln + 1's boxes (every rank's)
    MKN_KUL_FN_SIG_RET std::vector<damn::core::Point<int, dimension>> tags_(int ln);
    MKN_KUL_FN_SIG_RET std::vector<Box_t>
    cluster_(int ln, std::vector<damn::core::Point<int, dimension>> const& tags);
    MKN_KUL_FN_SIG_RET std::vector<Box_t> cluster_(int ln) { return cluster_(ln, tags_(ln)); }
    // regrid_'s edge rule: level ln + 1 kept as it is while it still covers level ln's tags (grown
    //  by the tag buffer) and level ln + 2 can still follow its own (level ln + 1's tags clear of
    //  its edge by the nesting buffer), on every rank; never with no tag on any rank. fine_tags:
    //  level ln + 1's tags where it made them
    MKN_KUL_FN_SIG_RET bool
    finer_still_covers_(int ln, std::vector<damn::core::Point<int, dimension>> const& tags,
                        std::optional<std::vector<damn::core::Point<int, dimension>>>& fine_tags);
    MKN_KUL_FN_SIG_RET std::vector<std::vector<Box_t>> pretag_();
    // the levels finer than from re-clustered (tagging) at t; always: re-made even where their
    //  boxes did not change (SAMRAI's)
    void regrid_(double t, int from = 0, bool always = false);
    // regrid_mode high, auto: the finer levels of ln regridded at SAMRAI's regrid points, after a
    //  step of ln to t (last: ln's last substep of its coarser level's step)
    void after_step_(int ln, double t, bool last);
    void regrid_after_step_(int ln, double t); // after_step_'s regrid, at a regrid point
    // regrid_mode auto at a regrid point of ln: the coarsest level from ln whose finer levels
    //  must be rebuilt (amr::first_to_rebuild over every rank's tags), none: kept
    MKN_KUL_FN_SIG_RET std::optional<int> auto_root_(int ln);
    // keep_finer: the finer levels stay (each to be regridded onto its own boxes in turn);
    //  moved: the same cells (a rebalance), the old ghosts valid: moved with the data
    //  (damn::amr::RegridGhosts), nothing refined or refilled from the coarser level
    void regrid_level_(int ln, std::vector<Box_t> const& boxes, double t, bool keep_finer = false,
                       bool moved = false);
    // -DDAMN_SUPER_DEBUG only: doc/simulator/simulator_sums.md
    void debug_regrid_(int ln, double t);
    // regrid_level_'s data: moved to the level's new boxes, the level relinked, then its model's
    //  (solver::hybrid::regridded, solver::mhd::regridded)
    void regrid_hybrid_data_(int ln, auto const& map, std::vector<Box_t> const& old_cells, double t,
                             bool moved);
    // a hybrid level's resources whose ghosts a rebalance moves (every field grid, the old level
    //  ghost particles), from this rank's patches (a rank without any has no transfers)
    MKN_KUL_FN_SIG_RET damn::amr::RegridGhosts moved_ghosts_(int ln);
    void regrid_mhd_data_(int ln, auto const& map, std::vector<Box_t> const& old_cells, double t);
    // a new level ln's data, from the coarser level (regrid_, initialization)
    void initialize_refined_level_(int ln, double t);

    // a level ghost particle lives in one patch, its cell's owner (Surroundings): the others'
    //  copies of a split dropped, old (initialization, regrid, restart) or new (coarse step)

    // what each model's solvers use of a level
    MKN_KUL_FN_SIG_RET solver::hybrid::HybridLevel<opts> hybrid_level_(std::size_t const ln)
    {
        solver::hybrid::HybridLevel<opts> level{hierarchy_, models_,     lb_.log,
                                                ln,         &work_mode_, &timeline_};
        if (executor_)
        {
            level.executor = executor_.get();
            level.group    = ln == 0 and work_groups_.coarse > 0 ? 1 : 0;
            level.chunk_tasks
                = (ln == 0 ? work_groups_.coarse_chunks : work_groups_.finer_chunks)
                  * std::max<std::size_t>(work_groups_.finer + work_groups_.coarse, 1);
        }
        if (cluster_steps_)
        {
            level.clusters = &step_clusters_(ln);
            if (!stage_driver_)
                if (auto* const lag = lag_steps_(ln); lag and lag->tuning.lagged)
                    level.lag = lag;
        }
        level.driver = stage_driver_;
        if (stage_driver_) // for the driver's schedule: per cluster, else the level as one
        {
            if (step_coupled_.size() <= ln)
                step_coupled_.resize(hierarchy_.boxes.max_levels);
            if (cluster_steps_)
                step_coupled_[ln] = coupled_of_(ln, *level.clusters);
            else if constexpr (Models_t::hybrid_on)
            {
                std::vector<std::vector<std::size_t>> whole(1);
                for (std::size_t i = 0; i < level.size(); ++i)
                    whole[0].push_back(i);
                step_coupled_[ln] = coupled_of_(ln, whole);
            }
            level.coupled = &step_coupled_[ln];
        }
        return level;
    }
    MKN_KUL_FN_SIG_RET std::vector<std::uint8_t>
    coupled_of_(std::size_t ln, std::vector<std::vector<std::size_t>> const& clusters);
    // the cells of level ln the finer level reads (Simulator::coupled), grown by margin cells,
    //  none if no finer
    MKN_KUL_FN_SIG_RET std::vector<Box_t> coupled_region_(std::size_t ln, int margin);
    // mode coupling's margin, in level cells (damn::core::ClustersCoupling)
    MKN_KUL_FN_SIG_RET int coupling_margin_() const;
    MKN_KUL_FN_SIG_RET static bool in_region_(Box_t const& box, std::vector<Box_t> const& region);
    // level ln's clusters (clusters(ln)) for its step, kept per decomposition
    MKN_KUL_FN_SIG_RET std::vector<std::vector<std::size_t>> const& step_clusters_(std::size_t ln);
    // clusters coupling lag with a finer level: level ln's lagged stages (HybridLevel::lag),
    //  kept with step_clusters_ (after it); else none
    MKN_KUL_FN_SIG_RET solver::hybrid::LagSteps<dimension>* lag_steps_(std::size_t ln);
    // level ln's stages held back by its last step (clusters coupling lag), if any
    void finish_lagged_(std::size_t ln);
    // work_mode groups: work_groups_.segments more of them (0: as many as spread them evenly
    //  over the finer steps)
    void progress_lagged_(std::size_t ln);
    // clusters coupling retune: level ln's step timed (from step_started_, the slowest rank's),
    //  whether its next is lagged
    void step_started_(std::size_t ln);
    void retune_lag_(std::size_t ln);
    // level ln's step (ln > 0) timed into its coarser level's lag tuning
    void finer_step_done_(std::size_t ln);
    MKN_KUL_FN_SIG_RET solver::mhd::MHDLevel<opts> mhd_level_(std::size_t const ln)
    {
        return {hierarchy_, models_, ln};
    }
    MKN_KUL_FN_SIG_RET solver::fully_kinetic::FKLevel<opts> fk_level_(std::size_t const ln)
    {
        return {hierarchy_, models_, ln};
    }

    // damn::amr::advance's hooks
    void advance_level_(int ln, damn::amr::Step const& step);
    void prepare_step_(int ln, double t);
    void first_step_(int ln, double t, double coarse_t, double coarse_dt);
    void last_step_(int ln);
    void synchronize_(int ln, double t);
    // on_substep_end's calls: level 0's substeps are its steps, a level 0 step's end is the
    //  caller's (advance returns)
    void substep_end_(std::size_t const ln, double const t)
    {
        auto const& now       = stepper_.time(); // advance() adds dt after the levels
        auto const level0_end = now.t + now.dt;
        if (!on_substep_end or ln == 0
            or std::abs(t - level0_end) <= 1e-12 * std::max(1., std::abs(level0_end)))
            return;
        on_substep_end(ln, t);
    }

    input::Simulation input_; // what the components are built from
    // std::cout as the input's log asks, for the lifetime of the members after it
    damn::CoutRedirect cout_redirect_{rank_log_file(input_.log)};
    damn::amr::cartesian::Hierarchy<dimension> hierarchy_; // the levels: boxes, links, ranks
    std::vector<std::vector<Box_t>> refinement_boxes_;     // per level, in that level's cells
    // refinement="tagging": what to tag on, how to cluster, every how many level 0 steps
    std::optional<amr::Tagging> tagging_;     // hybrid levels' (hybrid_method); set: tagging on
    std::optional<amr::Tagging> mhd_tagging_; // MHD levels' (mhd_method)
    damn::amr::ClusteringOptions<dimension> clustering_;
    std::vector<std::vector<Box_t>> clustered_; // per level: the boxes it was clustered to
    int regrid_interval_ = 2;                   // SAMRAI's for ratio 2 with time refinement
    // normal: plamn's; high, auto: SAMRAI's regrid points, auto the other code's
    // (etc/compare/phare):
    //  doc/simulator/simulator.md
    using RegridMode        = input::Regrid::Mode;
    RegridMode regrid_mode_ = RegridMode::normal;
    // levels' decoupled cells chopped apart from their coupled ones (simulation/AMR/decoupling)
    DecouplingSpec decoupling_ = DecouplingSpec::of<DecouplingMode::none>();
    // how a hybrid level's patch work and the copy after it run (simulation/work_mode)
    solver::WorkModeSpec work_mode_{};
    // the hybrid levels' threaded work, when (simulation/work_mode/timeline)
    solver::WorkTimeline timeline_{};
    bool cluster_steps_ = false; // work_mode/clusters
    WorkGroups work_groups_{};   // work_mode/groups
    bool lag_log_ = false;       // PLAMN_LAG_LOG: rank 0 prints each lagged level's step (stderr)
    std::vector<std::chrono::steady_clock::time_point> step_started_at_{}; // per level
    std::unique_ptr<damn::core::Executor> executor_{};
    // damn::core::fan_out's tasks to executor_'s finer group while it is (destroyed before it),
    //  else to the pools: this simulator's route among the live ones' (detail::install_fan_out),
    //  taken out when it goes, the newest left's put back
    struct FanOutInstalled
    {
        FanOutInstalled()                                  = default;
        FanOutInstalled(FanOutInstalled const&)            = delete;
        FanOutInstalled& operator=(FanOutInstalled const&) = delete;
        ~FanOutInstalled();
        void install(damn::core::FanOutTo const& route);
    } fan_out_installed_{};                               // with work_mode/groups or pools
    bool advancing_                            = false;   // in advance(): no advance within
    solver::hybrid::StageDriver* stage_driver_ = nullptr; // a step's, StepOps::advance(.., driver)
    // per level: the generations its clusters are of (its, the finer level's for coupling), them
    std::vector<std::tuple<std::uint64_t, std::uint64_t, std::vector<std::vector<std::size_t>>>>
        step_clusters_of_{};
    std::vector<std::vector<std::uint8_t>> step_coupled_{}; // per level, its step's clusters'
    // per level, lag_steps_'s: the generations of step_clusters_of_ they are of, them
    std::vector<std::tuple<std::uint64_t, std::uint64_t,
                           std::optional<solver::hybrid::LagSteps<dimension>>>>
        lag_steps_of_{};
    // refinement="tagging": every level's boxes found from B alone before any particle is made
    //  (simulation/AMR/refinement/tagging/pretag: Python's ph.regridding(pretag=True))
    bool pretag_enabled_ = false;
    // simulation/AMR/refinement/tagging/tag_boxes: levels 1... made from these at initialization
    std::vector<std::vector<Box_t>> supplied_tag_boxes_{};
    damn::amr::cartesian::Shape<dimension> shape_; // how its boxes become patches
    load_balancer::LoadBalancer<dimension> lb_;    // its input, its checks, its decomposition log


    std::vector<int> domainBox_;
    std::vector<double> cellWidth_;
    damn::amr::Stepper<dimension> stepper_;
    timestepper::CFL cfl_{};
    // a start or a restart (its dt or mode may differ): the substep weights, the stepper's
    //  levels' dts and split afresh, the first step's dt
    void start_stepping_();
    // the input's external field, if any (core/models/external_field.hpp): set on a level's
    //  patches at t whenever the level is made, moved or loaded, and after each of its steps
    //  when it depends on time; nothing reads it yet
    std::optional<core::ExternalField<dimension>> external_field_;
    void set_external_field_(std::size_t ln, double t);
    // this rank's bound of level ln (hybrid: whistler, MHD: fast + Hall, diffusive; -1: a
    //  non-finite speed)
    double level_bound_(std::size_t ln, timestepper::CFL const& cfl);
    bool isInitialized_ = false;
    bool timing_        = false; // this simulator started the scope timers
};

} // namespace plamn

// the definitions, by concern
#include "plamn/simulator/simulator_access.hpp"   // IWYU pragma: export
#include "plamn/simulator/simulator_advance.hpp"  // IWYU pragma: export
#include "plamn/simulator/simulator_budget.hpp"   // IWYU pragma: export
#include "plamn/simulator/simulator_computed.hpp" // IWYU pragma: export
#include "plamn/simulator/simulator_levels.hpp"   // IWYU pragma: export
#include "plamn/simulator/simulator_regrid.hpp"   // IWYU pragma: export
#include "plamn/simulator/simulator_restarts.hpp" // IWYU pragma: export
#include "plamn/simulator/simulator_setup.hpp"    // IWYU pragma: export
#include "plamn/simulator/simulator_sums.hpp"     // IWYU pragma: export

#endif // PLAMN_SIMULATOR_SIMULATOR_HPP
