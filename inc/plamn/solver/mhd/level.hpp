#ifndef PLAMN_SOLVER_MHD_LEVEL_HPP
#define PLAMN_SOLVER_MHD_LEVEL_HPP

// what the MHD model's advance uses of a level: its patches, its states' and E's ghost fills
//  (patch ghosts, level ghosts, physical boundaries), its transfers over the hierarchy

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy
// IWYU pragma: no_forward_declare plamn::solver::Models

#include "plamn/core/boundary/physical_boundaries.hpp"

#include "plamn/amr/level_pairs.hpp"
#include "plamn/amr/refine.hpp"

#include "plamn/hierarchy/ghosts.hpp"
#include "plamn/hierarchy/sums.hpp"
#include "plamn/hierarchy/transfers.hpp"

#include "plamn/solver/mhd/model.hpp"
#include "plamn/solver/models.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/copy_dao.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/physical_boundary.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cstddef>
#include <deque>
#include <format>
#include <string>
#include <utility>
#include <vector>


namespace plamn::solver::mhd
{
// state s's resources' key (MHDState_<s>): its rho, Etot, rhoV, B
MKN_KUL_FN_SIG_RET inline std::string state_key(std::size_t s);

template<auto opts>
struct MHDLevel
{
    static constexpr std::size_t dimension = opts.dimension;

    damn::amr::cartesian::Hierarchy<dimension>& hierarchy;
    Models<opts>& models;
    std::size_t ln;

    MKN_KUL_FN_SIG_RET std::size_t number() const { return ln; }
    MKN_KUL_FN_SIG_RET auto& data() { return models.mhd.levels[static_cast<int>(ln)]; }
    MKN_KUL_FN_SIG_RET auto mesh_size() const
    {
        return damn::amr::mesh_size(hierarchy.boxes, static_cast<int>(ln));
    }
    // fn(patch) for every local patch
    void per_patch(auto&& fn);

    // state s's patch ghosts, level ghosts from the coarser level at t (B divergence free), then
    //  the physical boundaries'
    void fill_state_ghosts(std::size_t s, double t);
    // E's patch ghosts, then the physical boundaries'
    void fill_electric_ghosts(double t);
    void sums(char const* stage, double t); // -DDAMN_SUPER_DEBUG only

    // with the coarser level
    MKN_KUL_FN_SIG_RET MHDLevel coarser() const { return {hierarchy, models, ln - 1}; }
    void refine(auto const& op, damn::amr::LevelRegion region,
                std::vector<damn::amr::LevelPair> const& pairs, double alpha = 0);
    void coarsen(auto const& op, std::vector<damn::amr::LevelPair> const& pairs);
    void copy(auto how, std::string const& key);
    MKN_KUL_FN_SIG_RET double old_time() const { return hierarchy.levels[ln].old_t; }
    MKN_KUL_FN_SIG_RET int time_ratio() const
    {
        return damn::amr::cartesian::time_ratio(hierarchy, ln);
    }
    // its last step's share of its coarser level's step (flux sums' weight)
    MKN_KUL_FN_SIG_RET double substep_weight() const { return hierarchy.levels[ln].substep_weight; }
};

} // namespace plamn::solver::mhd

namespace plamn::solver::mhd::detail
{
// state s's level ghost pairs (rho, Etot, rhoV: old, the state's, new): built once per thread
template<auto opts>
MKN_KUL_FN_SIG_RET std::vector<damn::amr::LevelPair> const& state_pairs(std::size_t s);
} // namespace plamn::solver::mhd::detail

namespace plamn::solver::mhd
{

inline std::string state_key(std::size_t const s)
{
    return "MHDState_" + std::to_string(s);
}

template<auto opts>
void MHDLevel<opts>::per_patch(auto&& fn)
{
    for (auto& patch : data().data)
        fn(*patch);
}

template<auto opts>
void MHDLevel<opts>::fill_state_ghosts(std::size_t const s, double const t)
{
    using Patch_t = MHDModel<opts>::Patch_t;
    hierarchy::fill_ghosts(hierarchy, models, ln, state_key(s), t,
                           [&]() -> auto const& { return detail::state_pairs<opts>(s); });
    if (ln > 0) // B's level ghosts, after the state's: refined, then made divergence free
    {
        auto const B = Patch_t::state_name("B", s);
        hierarchy::refine(
            hierarchy, models, ln, amr::FieldRefiner{}, damn::amr::LevelRegion::LevelGhosts,
            amr::kept_vector_pairs("B_old", B, "B"), damn::amr::cartesian::alpha(hierarchy, ln, t));
        hierarchy::touch_up_level_ghosts(hierarchy, models, ln, B);
    }
    damn::amr::physical_boundaries(hierarchy.boxes, data(), ln, [&](auto& patch, auto regions) {
        auto& u = patch.states[s];
        core::fill_physical_boundaries(models.mhd.boundaries, std::move(regions), patch.layout,
                                       u.rho, u.Etot, u.rhoV, u.B);
    });
}

template<auto opts>
void MHDLevel<opts>::fill_electric_ghosts(double)
{
    hierarchy::copy(hierarchy, models, ln, damn::amr::fill_ghosts, "MHD_E");
    damn::amr::physical_boundaries(hierarchy.boxes, data(), ln, [&](auto& patch, auto regions) {
        core::fill_physical_boundaries(models.mhd.boundaries, std::move(regions), patch.layout,
                                       patch.E);
    });
}

template<auto opts>
void MHDLevel<opts>::sums(char const* const stage, double const t)
{
    hierarchy::sums(hierarchy, models, ln, stage, t);
}

template<auto opts>
void MHDLevel<opts>::refine(auto const& op, damn::amr::LevelRegion const region,
                            std::vector<damn::amr::LevelPair> const& pairs, double const alpha)
{
    hierarchy::refine(hierarchy, models, ln, op, region, pairs, alpha);
}

template<auto opts>
void MHDLevel<opts>::coarsen(auto const& op, std::vector<damn::amr::LevelPair> const& pairs)
{
    hierarchy::coarsen(hierarchy, models, ln, op, pairs);
}

template<auto opts>
void MHDLevel<opts>::copy(auto const how, std::string const& key)
{
    hierarchy::copy(hierarchy, models, ln, how, key);
}

} // namespace plamn::solver::mhd

namespace plamn::solver::mhd::detail
{

// a deque: the vectors handed out stay where they are as states are added
template<auto opts>
std::vector<damn::amr::LevelPair> const& state_pairs(std::size_t const s)
{
    using Patch_t = MHDModel<opts>::Patch_t;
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

} // namespace plamn::solver::mhd::detail

#endif // PLAMN_SOLVER_MHD_LEVEL_HPP
