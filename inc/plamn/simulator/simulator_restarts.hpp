#ifndef PLAMN_SIMULATOR_SIMULATOR_RESTARTS_HPP
#define PLAMN_SIMULATOR_SIMULATOR_RESTARTS_HPP

// plamn::Simulator: restarts, only between steps; the file and what it stores:
// doc/restarts/restarts.md. Loading needs the ranks that wrote it
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

#include "plamn/solver/fully_kinetic/restarts.hpp"
#include "plamn/solver/hybrid/electron/closures.hpp"
#include "plamn/solver/hybrid/restarts.hpp"
#include "plamn/solver/levels.hpp"
#include "plamn/solver/mhd/restarts.hpp"
#include "plamn/solver/models.hpp"

#include "plamn/restarts/header.hpp"
#include "plamn/restarts/levels.hpp"
#include "plamn/restarts/paths.hpp"
#include "plamn/restarts/restarts.hpp"

#include "plamn/simulator/simulator.hpp" // IWYU pragma: keep (the class)

#include "damn/comm/comm.hpp"
#include "damn/core/logger.hpp"
#include "damn/hdf5/damn_hdf5.hpp"

#include "phlop/timing/scope.hpp"

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>



namespace plamn
{
template<auto opts>
bool Simulator<opts>::dump_restarts(double const timestamp, double const timestep)
{
    if (!restarts::due(restarts_, timestamp, timestep, stepper_.time().start))
        return false;
    write_restart_(restarts::restart_dir_for_time(restarts_.dir, timestamp));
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

    h5::HighFiveFile file{restarts::restart_file_in(dir),
                          h5::HiFile::Create | h5::HiFile::Truncate};
    auto const& now = stepper_.time();
    restarts::Header header{.time        = now.t,
                            .step        = now.steps,
                            .dt          = now.dt,
                            .levels      = static_cast<int>(hierarchy_.levels.size()),
                            .ranks       = hierarchy_.n_ranks,
                            .clustered   = static_cast<int>(clustered_.size()),
                            .serialized  = restarts_.serialized,
                            .timestepper = stepper_.clock_state()};
    if (lb_.schedule.check)
        header.rebalance.emplace(lb_.schedule.check->interval,
                                 lb_.schedule.check->steps_to_next_check);
    header.split = stepper_.split_state();
    restarts::write(file, header);
    restarts::write_levels(
        file, hierarchy_, models_, [this](std::size_t const ln) { return hybrid_level_(ln); },
        clustered_);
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
    h5::HighFiveFile file{restarts::restart_file_in(restarts_.load_path), h5::HiFile::ReadOnly};
    auto const header = restarts::read(file);
    if (header.ranks != hierarchy_.n_ranks)
        throw std::runtime_error("plamn Simulator: a restart written on "
                                 + std::to_string(header.ranks) + " ranks, loaded on "
                                 + std::to_string(hierarchy_.n_ranks) + ": not yet");
    // the clock continued at the start (start_stepping_), the split at the first advance
    stepper_.restore({.time  = header.time,
                      .steps = header.step,
                      .clock = header.timestepper,
                      .split = header.split});
    if (lb_.schedule.check and header.rebalance)
    {
        lb_.schedule.check->interval            = header.rebalance->first;
        lb_.schedule.check->steps_to_next_check = header.rebalance->second;
    }
    restarts::read_levels(
        file, header.levels, hierarchy_, models_,
        [this](int const ln) { solver::allocate(maker_(), ln); }, header.clustered, clustered_);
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
                solver::mhd::restart_loaded(model, level, stepper_.time().t);
            }
            else if constexpr (solver::is_fk_model_v<std::remove_cvref_t<decltype(model)>>)
                solver::fully_kinetic::restart_loaded(model, fk_level_(ln));
            else if (ln > 0 and models_.is_mhd(ln - 1))
                restart_loaded_over_mhd_(ln);
            else
                solver::hybrid::restart_loaded(model, hybrid_level_(ln));
        });
        prepare_step_(static_cast<int>(ln), stepper_.time().t);
    }
}

// a hybrid level over MHD, from the restored MHD level as the step that ended at the restart
//  left it (level_ghosts_over_mhd_)
template<auto opts>
void Simulator<opts>::restart_loaded_over_mhd_(std::size_t const ln)
{
    if constexpr (Models_t::hybrid_on and Models_t::mhd_on)
    {
        double const t = stepper_.time().t;
        level_ghosts_over_mhd_(ln, t > 0 ? simulator::coupling::Salt::ghosts_new(t)
                                         : simulator::coupling::Salt::ghosts_at_init);
        solver::hybrid::restart_loaded(models_.hybrid, hybrid_level_(ln), /*split_ghosts=*/false);
    }
}

} // namespace plamn

#endif // PLAMN_SIMULATOR_SIMULATOR_RESTARTS_HPP
