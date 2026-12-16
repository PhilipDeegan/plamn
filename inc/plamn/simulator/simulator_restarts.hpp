#ifndef PLAMN_SIMULATOR_SIMULATOR_RESTARTS_HPP
#define PLAMN_SIMULATOR_SIMULATOR_RESTARTS_HPP

// plamn::Simulator: restarts, only between steps; the file and what it stores:
// doc/simulator/simulator_restarts.md. Loading needs the ranks that wrote it
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

#include "plamn/amr/leases.hpp"
#include "plamn/amr/load_balancing.hpp"
#include "plamn/amr/untiled.hpp"

#include "plamn/models/hybrid/resources.hpp"

#include "plamn/solver/hybrid/electron/closures.hpp"
#include "plamn/solver/hybrid/restarts.hpp"
#include "plamn/solver/mhd/restarts.hpp"
#include "plamn/solver/models.hpp"

#include "plamn/simulator/hierarchy_stepper.hpp"
#include "plamn/simulator/restart_paths.hpp"
#include "plamn/simulator/simulator.hpp" // IWYU pragma: keep (the class)
#include "plamn/simulator/timestepper.hpp"

#include "damn/amr/hierarchy.hpp"
#include "damn/amr/time_refinement.hpp"
#include "damn/comm/broadcast.hpp"
#include "damn/comm/comm.hpp"
#include "damn/core/logger.hpp"
#include "damn/hdf5/damn_hdf5.hpp"

#include "dict.hpp"
#include "phlop/timing/scope.hpp"

#if DAMN_HAS_HIGHFIVE
#include "damn/hdf5/checkpoint.hpp"
#include "damn/hdf5/level_table.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>



namespace plamn
{
template<auto opts>
void Simulator<opts>::setup_restarts_()
{
    restarts_.start = std::chrono::steady_clock::now();
    auto const get  = [&](std::string const& key, auto const fallback) {
        return cppdict::get_value(dict_, "simulation/restarts/" + key, fallback);
    };
    restarts_.dir          = get("filePath", std::string{});
    restarts_.timestamps   = get("write_timestamps", std::vector<double>{});
    restarts_.elapsed      = get("elapsed_timestamps", std::vector<double>{});
    restarts_.serialized   = get("serialized_simulation", std::string{});
    restarts_.load_path    = get("loadPath", std::string{});
    restarts_.restart_time = get("restart_time", 0.);
    std::sort(restarts_.elapsed.begin(), restarts_.elapsed.end());
}

template<auto opts>
bool Simulator<opts>::dump_restarts(double const timestamp, double const timestep)
{
    if (restarts_.dir.empty())
        return false;
    if (!restarts_.load_path.empty() and timestamp == startTime_)
        return false; // just loaded from it

    bool due = std::any_of(restarts_.timestamps.begin(), restarts_.timestamps.end(),
                           [&](auto const t) { return std::abs(t - timestamp) < timestep / 2; });
    if (restarts_.next_elapsed < restarts_.elapsed.size())
    {
        // rank 0's clock: every rank decides the same
        double seconds
            = std::chrono::duration<double>(std::chrono::steady_clock::now() - restarts_.start)
                  .count();
        damn::comm::broadcast(seconds, 0);
        if (seconds >= restarts_.elapsed[restarts_.next_elapsed])
        {
            due = true;
            while (restarts_.next_elapsed < restarts_.elapsed.size()
                   and seconds >= restarts_.elapsed[restarts_.next_elapsed])
                ++restarts_.next_elapsed;
        }
    }
    if (!due)
        return false;
    write_restart_(simulator::restart_dir_for_time(restarts_.dir, timestamp));
    return true;
}

template<auto opts>
void Simulator<opts>::write_restart_(std::string const& dir)
{
    DAMN_LOG_SCOPE(1, "Simulator::write_restart_");
#if DAMN_HAS_HIGHFIVE
    using namespace damn::hdf5;
    if (hierarchy_.rank == 0)
        std::filesystem::create_directories(dir);
    damn::comm::barrier();

    h5::HighFiveFile file{simulator::restart_file_in(dir),
                          h5::HiFile::Create | h5::HiFile::Truncate};
    file.write_attribute("/restart", "time", currentTime_);
    file.write_attribute("/restart", "step", steps_);
    file.write_attribute("/restart", "dt", dt_);
    file.write_attribute("/restart", "levels", static_cast<int>(hierarchy_.levels.size()));
    file.write_attribute("/restart", "ranks", hierarchy_.n_ranks);
    file.write_attribute("/restart", "serialized_simulation", restarts_.serialized);
    file.write_attribute("/restart", "clustered", static_cast<int>(clustered_.size()));
    if (rebalance_check_)
    {
        file.write_attribute("/restart", "rebalance_interval",
                             static_cast<std::uint64_t>(rebalance_check_->interval));
        file.write_attribute("/restart", "rebalance_steps_to_next_check",
                             static_cast<std::uint64_t>(rebalance_check_->steps_to_next_check));
    }
    { // the timestepper as it is: a restart of the same mode resumes it (its times bit for bit)
        auto const ts = *stepper_.state().timestepper;
        file.write_attribute("/restart", "timestepper_mode", ts.mode);
        file.write_attribute("/restart", "timestepper_dt", ts.dt);
        file.write_attribute("/restart", "timestepper_start", ts.start);
        file.write_attribute("/restart", "timestepper_steps", ts.steps);
        file.write_attribute("/restart", "timestepper_compensation", ts.compensation);
    }
    // the substeps' split across steps: each level's dt_max, the last regrid's
    if (auto const split = stepper_.state().split)
    {
        auto const& s = *split;
        file.write_attribute("/restart", "stepping_dt_max", s.dt_max);
        file.write_attribute("/restart", "stepping_last_finest", s.last_finest);
    }

    // each level by its model: what it stores, around the writing (hybrid: restart_writing)
    auto const hybrid_writing = [&](std::size_t const ln, bool const writing) {
        models_.visit(ln, [&](auto& model) {
            if constexpr (solver::is_hybrid_model_v<std::remove_cvref_t<decltype(model)>>)
                solver::hybrid::restart_writing(model, hybrid_level_(ln), writing);
        });
    };
    for (std::size_t ln = 0; ln < hierarchy_.levels.size(); ++ln)
        hybrid_writing(ln, /*writing=*/true);
    for (std::size_t ln = 0; ln < hierarchy_.levels.size(); ++ln)
        models_.visit(ln, [&](auto& model) {
            auto& ld          = model.levels[static_cast<int>(ln)];
            auto const& names = restart_names_(model);
            amr::Leases leases;                      // tiled fields:
            leases.add(ld, names, amr::Lease::read); //  untiled to write
            models::with_restart_data(ld, models::RestartIO::write, [&](auto& data) {
                write_checkpoint(file, "/level" + std::to_string(ln), hierarchy_.boxes.levels[ln],
                                 data, names);
            });
        });
    for (std::size_t ln = 0; ln < clustered_.size(); ++ln)
        write_boxes(file, "/clustered" + std::to_string(ln), clustered_[ln]);
    for (std::size_t ln = 0; ln < hierarchy_.levels.size(); ++ln)
        hybrid_writing(ln, /*writing=*/false);
#else
    throw std::runtime_error("plamn Simulator: restarts need HDF5 (damn_hdf5): " + dir);
#endif
}

template<auto opts>
void Simulator<opts>::load_restart_()
{
    DAMN_LOG_SCOPE(1, "Simulator::load_restart_");
#if DAMN_HAS_HIGHFIVE
    using namespace damn::hdf5;
    h5::HighFiveFile file{simulator::restart_file_in(restarts_.load_path), h5::HiFile::ReadOnly};

    if (auto const ranks = file.read_attribute<int>("/restart", "ranks");
        ranks != hierarchy_.n_ranks)
        throw std::runtime_error("plamn Simulator: a restart written on " + std::to_string(ranks)
                                 + " ranks, loaded on " + std::to_string(hierarchy_.n_ranks)
                                 + ": not yet");
    startTime_   = file.read_attribute<double>("/restart", "time");
    currentTime_ = startTime_;
    steps_       = file.read_attribute<int>("/restart", "step");
    if (rebalance_check_ and file.file().getGroup("/restart").hasAttribute("rebalance_interval"))
    {
        rebalance_check_->interval = static_cast<std::size_t>(
            file.read_attribute<std::uint64_t>("/restart", "rebalance_interval"));
        rebalance_check_->steps_to_next_check = static_cast<std::size_t>(
            file.read_attribute<std::uint64_t>("/restart", "rebalance_steps_to_next_check"));
    }
    // the timestepper as it was (none: an older restart, started afresh from its time)
    typename HierarchyStepper<dimension>::State restored;
    if (file.file().getGroup("/restart").hasAttribute("timestepper_steps"))
        restored.timestepper = Timestepper::State{
            .mode         = file.read_attribute<int>("/restart", "timestepper_mode"),
            .dt           = file.read_attribute<double>("/restart", "timestepper_dt"),
            .start        = file.read_attribute<double>("/restart", "timestepper_start"),
            .steps        = file.read_attribute<std::uint64_t>("/restart", "timestepper_steps"),
            .compensation = file.read_attribute<double>("/restart", "timestepper_compensation")};
    // the split as it was (restored at the first advance); none: afresh (an older restart, or one
    //  dumped before any step)
    if (file.file().getGroup("/restart").hasAttribute("stepping_dt_max"))
        restored.split = damn::amr::TimeRefinementState{
            .dt_max      = file.read_attribute<std::vector<double>>("/restart", "stepping_dt_max"),
            .last_finest = file.read_attribute<int>("/restart", "stepping_last_finest")};
    stepper_.restore(restored);

    auto const n_levels = file.read_attribute<int>("/restart", "levels");
    for (int ln = 0; ln < n_levels; ++ln)
    {
        auto const group  = "/level" + std::to_string(ln);
        auto const stored = read_level<dimension>(file, group + "/level", ln);
        damn::amr::set_level(hierarchy_.boxes, stored.level);
        allocate_level_(ln);
        models_.visit(static_cast<std::size_t>(ln), [&](auto& model) {
            auto& ld          = model.levels[ln];
            auto const& names = restart_names_(model);
            amr::Leases leases;                      // tiled fields: read
            leases.add(ld, names, amr::Lease::fill); //  untiled, written back
            models::with_restart_data(ld, models::RestartIO::read, [&](auto& data) {
                read_checkpoint(file, group, hierarchy_.boxes.levels[ln], data, names);
            });
        });
    }
    clustered_.resize(static_cast<std::size_t>(file.read_attribute<int>("/restart", "clustered")));
    for (std::size_t ln = 0; ln < clustered_.size(); ++ln)
        clustered_[ln] = read_boxes<dimension>(file, "/clustered" + std::to_string(ln));

    rebuild_after_load_();
#else
    throw std::runtime_error("plamn Simulator: restarts need HDF5 (damn_hdf5)");
#endif
}

// what the running simulator holds between steps, from what was stored: the model's, and every
// level's old copies
template<auto opts>
void Simulator<opts>::rebuild_after_load_()
{
    for (std::size_t ln = 0; ln < hierarchy_.levels.size(); ++ln)
    {
        models_.visit(ln, [&](auto& model) {
            if constexpr (solver::is_mhd_model_v<std::remove_cvref_t<decltype(model)>>)
            {
                auto level = mhd_level_(ln);
                solver::mhd::restart_loaded(model, level, currentTime_);
            }
            else
                solver::hybrid::restart_loaded(model, hybrid_level_(ln));
        });
        prepare_step_(static_cast<int>(ln), currentTime_);
    }
}

} // namespace plamn

#endif // PLAMN_SIMULATOR_SIMULATOR_RESTARTS_HPP
