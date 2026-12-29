#ifndef PLAMN_SOLVER_COUPLING_NAMES_HPP
#define PLAMN_SOLVER_COUPLING_NAMES_HPP

// MHD under hybrid: which levels are MHD's, and what an MHD level names a hybrid field, for the
//  transfers between a hybrid level and the MHD level under it: doc/simulator/coupling.md

// IWYU pragma: no_forward_declare plamn::models::MHDPatch

#include "plamn/models/mhd/patch.hpp"

#include "damn/amr/level_map.hpp"

#include <array>
#include <format>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>


namespace plamn::solver::coupling
{
template<typename>
inline constexpr bool is_mhd_patch_v = false;
template<auto opts>
inline constexpr bool is_mhd_patch_v<models::MHDPatch<opts>> = true;

// a level's patch data type is MHD's (LevelData holds patches by unique_ptr)
template<typename LevelData>
inline constexpr bool is_mhd_level_v
    = is_mhd_patch_v<std::decay_t<decltype(*std::declval<LevelData&>().data[0])>>;

// what the MHD level under a hybrid one holds a hybrid name as
inline std::string mhd_name(std::string const& hybrid);
// pairs as the coarse MHD level names them
inline std::vector<damn::amr::LevelPair> to_mhd_coarse(std::vector<damn::amr::LevelPair> pairs);



std::string mhd_name(std::string const& hybrid)
{
    std::array<std::pair<std::string_view, std::string_view>, 4> constexpr prefixes{{
        {"EM_B_old_", "B_old_"}, // the old ones first: EM_B_ prefixes them too
        {"EM_E_old_", "E_old_"},
        {"EM_B_", "B_"},
        {"EM_E_", "E_"},
    }};
    for (auto const& [h, m] : prefixes)
        if (hybrid.starts_with(h))
            return std::string{m} + hybrid.substr(h.size());
    return hybrid;
}

std::vector<damn::amr::LevelPair> to_mhd_coarse(std::vector<damn::amr::LevelPair> pairs)
{
    for (auto& p : pairs)
    {
        p.coarse = mhd_name(p.coarse);
        if (!p.coarse_new.empty())
            p.coarse_new = mhd_name(p.coarse_new);
    }
    return pairs;
}

} // namespace plamn::solver::coupling

#endif // PLAMN_SOLVER_COUPLING_NAMES_HPP
