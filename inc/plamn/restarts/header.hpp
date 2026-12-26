#ifndef PLAMN_RESTARTS_HEADER_HPP
#define PLAMN_RESTARTS_HEADER_HPP

// a restart file's /restart attributes: the run's time and steps, the hierarchy's shape, the
//  stepping and load balancing state it continues with: doc/restarts/restarts.md

#include "damn/amr/stepper.hpp"
#include "damn/amr/time_refinement.hpp"
#include "damn/hdf5/damn_hdf5.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace plamn::restarts
{
struct Header
{
    double time = 0;
    int step    = 0;
    double dt   = 0;
    int levels = 0, ranks = 0, clustered = 0;
    std::string serialized{};
    // automatic rebalances: the check's interval, its steps to the next check
    std::optional<std::pair<std::size_t, std::size_t>> rebalance{};
    // the timestepper as it was: a restart of the same mode resumes it (its times bit for bit);
    //  none: an older restart, started afresh from its time
    std::optional<damn::amr::StepClock> timestepper{};
    // the substeps' split across steps (each level's dt_max, the last regrid's); none: afresh (an
    //  older restart, or one written before any step)
    std::optional<damn::amr::TimeRefinementState> split{};
};

#if DAMN_HAS_HIGHFIVE
void write(damn::hdf5::h5::HighFiveFile& file, Header const& h);
MKN_KUL_FN_SIG_RET Header read(damn::hdf5::h5::HighFiveFile& file);
} // namespace plamn::restarts

namespace plamn::restarts::detail
{
template<typename T>
MKN_KUL_FN_SIG_RET T attribute(damn::hdf5::h5::HighFiveFile& file, char const* name);
} // namespace plamn::restarts::detail

namespace plamn::restarts
{



inline void write(damn::hdf5::h5::HighFiveFile& file, Header const& h)
{
    auto const set = [&](char const* const name, auto const& value) {
        file.write_attribute("/restart", name, value);
    };
    set("time", h.time);
    set("step", h.step);
    set("dt", h.dt);
    set("levels", h.levels);
    set("ranks", h.ranks);
    set("serialized_simulation", h.serialized);
    set("clustered", h.clustered);
    if (h.rebalance)
    {
        set("rebalance_interval", static_cast<std::uint64_t>(h.rebalance->first));
        set("rebalance_steps_to_next_check", static_cast<std::uint64_t>(h.rebalance->second));
    }
    if (h.timestepper)
    {
        set("timestepper_mode", static_cast<int>(h.timestepper->mode));
        set("timestepper_dt", h.timestepper->dt);
        set("timestepper_start", h.timestepper->start);
        set("timestepper_steps", h.timestepper->steps);
        set("timestepper_compensation", h.timestepper->compensation);
        set("timestepper_first_level0_dt", h.timestepper->first_level0_dt);
    }
    if (h.split)
    {
        set("stepping_dt_max", h.split->dt_max);
        set("stepping_last_finest", h.split->last_finest);
    }
}

inline Header read(damn::hdf5::h5::HighFiveFile& file)
{
    using detail::attribute;
    auto const has = [&](char const* const name) {
        return file.file().getGroup("/restart").hasAttribute(name);
    };
    Header h{.time       = attribute<double>(file, "time"),
             .step       = attribute<int>(file, "step"),
             .dt         = attribute<double>(file, "dt"),
             .levels     = attribute<int>(file, "levels"),
             .ranks      = attribute<int>(file, "ranks"),
             .clustered  = attribute<int>(file, "clustered"),
             .serialized = attribute<std::string>(file, "serialized_simulation")};
    if (has("rebalance_interval"))
        h.rebalance.emplace(
            static_cast<std::size_t>(attribute<std::uint64_t>(file, "rebalance_interval")),
            static_cast<std::size_t>(
                attribute<std::uint64_t>(file, "rebalance_steps_to_next_check")));
    if (has("timestepper_steps"))
        h.timestepper = damn::amr::StepClock{
            .mode  = static_cast<damn::amr::StepMode>(attribute<int>(file, "timestepper_mode")),
            .dt    = attribute<double>(file, "timestepper_dt"),
            .start = attribute<double>(file, "timestepper_start"),
            .steps = attribute<std::uint64_t>(file, "timestepper_steps"),
            .compensation    = attribute<double>(file, "timestepper_compensation"),
            .first_level0_dt = has("timestepper_first_level0_dt")
                                   ? attribute<double>(file, "timestepper_first_level0_dt")
                                   : -1};
    if (has("stepping_dt_max"))
        h.split = damn::amr::TimeRefinementState{
            .dt_max      = attribute<std::vector<double>>(file, "stepping_dt_max"),
            .last_finest = attribute<int>(file, "stepping_last_finest")};
    return h;
}
} // namespace plamn::restarts

namespace plamn::restarts::detail
{
template<typename T>
T attribute(damn::hdf5::h5::HighFiveFile& file, char const* const name)
{
    return file.read_attribute<T>("/restart", name);
}
} // namespace plamn::restarts::detail

namespace plamn::restarts
{
#endif

} // namespace plamn::restarts

#endif // PLAMN_RESTARTS_HEADER_HPP
