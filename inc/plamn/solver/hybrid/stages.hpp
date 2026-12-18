#ifndef PLAMN_SOLVER_HYBRID_STAGES_HPP
#define PLAMN_SOLVER_HYBRID_STAGES_HPP

// a hybrid level's step as stages, each its work per cluster then the level's copy, run by a
//  driver (python's step hooks: doc/simulator/step_hooks.md) in place of the step's own order

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace plamn::solver::hybrid
{
// the step's stages, in order: each its work, then its copy
enum class StepStage : std::uint8_t {
    faraday1,     // B predicted from E; its ghosts
    ohm_average1, // J, the electrons, E; the average; its E's ghosts
    push1,        // the domain only push, the level ghosts' deposits; the border sums
    faraday2,     // the moments, B predicted from the average E; its ghosts
    ohm_average2, // J, the electrons, E; the average; its E's ghosts
    push2,        // the push; the particles leaving to their patches
    deposit2,     // the domains' and level ghosts' deposits; the border sums
    corrector,    // the moments, B corrected; its ghosts
    ohm3,         // J, the electrons, E; its ghosts
};
inline constexpr std::size_t n_step_stages = 9;
inline constexpr std::array<std::string_view, n_step_stages> step_stage_names{
    "faraday1", "ohm_average1", "push1",     "faraday2", "ohm_average2",
    "push2",    "deposit2",     "corrector", "ohm3"};

// one level step's stages: compute(k, c) stage k's work on cluster c, exchange(k) its copy on the
//  level. In order: a cluster's stage k after exchange(k - 1), exchange(k) after every cluster's
//  stage k; each once, else throws. Held (held()): a cluster's stage k after its own and its
//  neighbours' stage k - 1 (its patches written by k - 1's copy first), exchange(k) optional:
//  doc/simulator/step_hooks.md#exchanges-per-cluster
struct StageTable
{
    virtual ~StageTable() = default;

    virtual std::size_t clusters() const = 0;
    virtual bool held() const            = 0;
    // cluster c read by the finer level (its level ghosts, its refines): a schedule's first
    virtual bool coupled(std::size_t c) const          = 0;
    virtual void compute(std::size_t k, std::size_t c) = 0;
    virtual void exchange(std::size_t k)               = 0;
    // compute(k, c) would neither raise nor wait (held: on other ranks' messages, polled for)
    virtual bool ready(std::size_t k, std::size_t c) = 0;
};

// what runs a step's stages (drive), instead of the step's own order
struct StageDriver
{
    virtual ~StageDriver()                 = default;
    virtual void drive(StageTable& stages) = 0;
};

} // namespace plamn::solver::hybrid

#endif /*PLAMN_SOLVER_HYBRID_STAGES_HPP*/
