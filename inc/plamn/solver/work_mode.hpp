#ifndef PLAMN_SOLVER_WORK_MODE_HPP
#define PLAMN_SOLVER_WORK_MODE_HPP

// how a level's patch work and the copy after it run: one after the other, or the copy in flight
//  while the work runs (damn::mpi::Copy): doc/simulator/work_mode.md

#include "damn/core/one_of.hpp"

#include <cstdint>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

namespace plamn::solver
{
enum class WorkMode : std::uint8_t { whole_patch, distance_first_overlaps };
} // namespace plamn::solver

template<>
struct mkn::kul::dao::names<plamn::solver::WorkMode>
{
    static constexpr char const* of[] = {"whole_patch", "distance_first_overlaps"};
};

namespace plamn::solver
{
// the level's patch work, then the copy
struct WholePatch
{
    void validate() const {}
};

// the copy in flight while the patch work runs: the patches feeding other ranks first, a peer's
//  message sent once its source patches are done, the messages received while the others run,
//  the rest of the copy after
struct DistanceFirstOverlaps
{
    void validate() const {}
};

// a spec per work mode (damn's one_of.hpp), in WorkMode's order
using WorkModeSpec = damn::core::OneOf<WorkMode, WholePatch, DistanceFirstOverlaps>;

} // namespace plamn::solver

#endif /*PLAMN_SOLVER_WORK_MODE_HPP*/
