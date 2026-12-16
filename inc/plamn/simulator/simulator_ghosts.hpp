#ifndef PLAMN_SIMULATOR_SIMULATOR_GHOSTS_HPP
#define PLAMN_SIMULATOR_SIMULATOR_GHOSTS_HPP

// plamn::Simulator: each model's ghost fills, by keys over hierarchy/ghosts.hpp
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

#include "plamn/core/boundary/physical_boundaries.hpp"

#include "plamn/amr/level_pairs.hpp"
#include "plamn/amr/refine.hpp"

#include "plamn/solver/mhd/model.hpp"

#include "plamn/simulator/simulator.hpp" // IWYU pragma: keep (the class)

#include "damn/amr/copy.hpp"
#include "damn/amr/level_map.hpp"

#include "plamn/hierarchy/ghosts.hpp"
#include "plamn/hierarchy/transfers.hpp"

#include <cstddef>
#include <deque>
#include <format>
#include <string>
#include <utility>
#include <vector>

namespace plamn
{
template<auto opts>
void Simulator<opts>::fill_magnetic_ghosts_(std::size_t const ln, std::string const& key,
                                            double const t)
{
    hierarchy::fill_ghosts(hierarchy_, models_, ln, key, t,
                           [&] { return amr::kept_vector_pairs("EM_B_old", key, "EM_B"); });
    if (ln > 0)
        hierarchy::touch_up_level_ghosts(hierarchy_, models_, ln, key);
    hierarchy::check_set(hierarchy_, data_(ln), ln, key, "magnetic ghosts");
}

template<auto opts>
void Simulator<opts>::fill_electric_ghosts_(std::size_t const ln, std::string const& key,
                                            double const t)
{
    hierarchy::fill_ghosts(hierarchy_, models_, ln, key, t,
                           [&] { return amr::kept_vector_pairs("EM_E_old", key, "EM_E"); });
    hierarchy::check_set(hierarchy_, data_(ln), ln, key, "electric ghosts");
}

// patch ghosts, level ghosts (from the coarser level at t), then the physical boundaries'
template<auto opts>
void Simulator<opts>::fill_mhd_state_ghosts_(std::size_t const ln, std::size_t const s,
                                             double const t)
{
    hierarchy::fill_ghosts(hierarchy_, models_, ln, mhd_state_key(s), t,
                           [&]() -> auto const& { return mhd_state_pairs_(s); });
    if (ln > 0)
        refine_mhd_level_ghosts_(ln, s, t);
    hierarchy::physical_boundaries(
        hierarchy_, models_.mhd.levels[static_cast<int>(ln)], ln, [&](auto& patch, auto regions) {
            auto& u = patch.states[s];
            core::fill_physical_boundaries(models_.mhd.boundaries, std::move(regions), patch.layout,
                                           u.rho, u.Etot, u.rhoV, u.B);
        });
}

template<auto opts>
void Simulator<opts>::fill_mhd_electric_ghosts_(std::size_t const ln, double)
{
    hierarchy::copy(hierarchy_, models_, ln, damn::amr::fill_ghosts, "MHD_E");
    hierarchy::physical_boundaries(
        hierarchy_, models_.mhd.levels[static_cast<int>(ln)], ln, [&](auto& patch, auto regions) {
            core::fill_physical_boundaries(models_.mhd.boundaries, std::move(regions), patch.layout,
                                           patch.E);
        });
}

// per state, the same every step: built once per thread (a deque: they stay where they are)
template<auto opts>
std::vector<damn::amr::LevelPair> const& Simulator<opts>::mhd_state_pairs_(std::size_t const s)
{
    using Patch_t = solver::MHDModel<opts>::Patch_t;
    static thread_local std::deque<std::vector<damn::amr::LevelPair>> by_state;
    while (by_state.size() <= s)
    {
        auto const k = by_state.size();
        auto& pairs  = by_state.emplace_back(std::vector<damn::amr::LevelPair>{
            {"rho_old", Patch_t::state_name("rho", k), "rho"},
            {"Etot_old", Patch_t::state_name("Etot", k), "Etot"}});
        for (auto const& p : amr::vector_pairs("rhoV_old", Patch_t::state_name("rhoV", k), "rhoV"))
            pairs.push_back(p);
    }
    return by_state[s];
}

// B's level ghosts, after the state's: refined, then made divergence free
template<auto opts>
void Simulator<opts>::refine_mhd_level_ghosts_(std::size_t const ln, std::size_t const s,
                                               double const t)
{
    using Patch_t = solver::MHDModel<opts>::Patch_t;
    auto const B  = Patch_t::state_name("B", s);
    hierarchy::refine(hierarchy_, models_, ln, amr::FieldRefiner{},
                      damn::amr::LevelRegion::LevelGhosts, amr::kept_vector_pairs("B_old", B, "B"),
                      hierarchy::alpha(hierarchy_, ln, t));
    hierarchy::touch_up_level_ghosts(hierarchy_, models_, ln, B);
}

} // namespace plamn

#endif // PLAMN_SIMULATOR_SIMULATOR_GHOSTS_HPP
