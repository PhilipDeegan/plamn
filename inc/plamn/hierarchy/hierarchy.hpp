#ifndef PLAMN_HIERARCHY_HIERARCHY_HPP
#define PLAMN_HIERARCHY_HIERARCHY_HPP

// the simulation's levels as data, model free: their boxes, each level's links (its patches'
//  neighbours, its map to the coarser level), the ranks they are spread over. Which model owns a
//  level, and what moves on it, is solver::Models'. The operations across it are free functions:
//  hierarchy/transfers.hpp, hierarchy/ghosts.hpp, hierarchy/regrid.hpp: doc/hierarchy/hierarchy.md

// IWYU pragma: no_include <format>

#include "damn/amr/cartesian/links.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/topology.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp" // IWYU pragma: keep (MKN_KUL_FN_SIG_RET)

#include <any>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <tuple>
#include <typeindex>
#include <vector>

namespace plamn::hierarchy
{
template<std::size_t dim>
struct Hierarchy
{
    struct Level;

    // a refine / coarsen's untiled field accessors (transfers.hpp), resolved once per patch types
    //  (fine, coarse: their accessors' type) and pairs
    using AccessKey
        = std::tuple<std::type_index, std::type_index, std::vector<damn::amr::LevelPair>>;

    damn::amr::Hierarchy<dim> boxes;
    std::vector<Level> levels;
    int rank       = 0;
    int n_ranks    = 1;
    int time_ratio = 0; // a finer level's steps a coarser one's; 0: by level (time_ratio_powers)
    // per level ln (from 1; none past the end: 2): its steps in level ln - 1's are boxes.ratio to
    //  this power, 1 between MHD levels without Hall (dt ~ dx), 2 where whistlers are (hybrid,
    //  Hall MHD: dt ~ dx^2), as PHARE's getMaxFinerLevelDt (PHARE #1658)
    std::vector<int> time_ratio_powers{};
    // the last level generation given out (Level::generation): never one twice in the
    //  hierarchy's life, a level made again included
    std::uint64_t generations = 0;
    damn::amr::Topology topology; // the ranks' nodes
    std::map<AccessKey, std::any, std::less<>> level_access{};

    // more than one rank: damn::mpi's transfers
    MKN_KUL_FN_SIG_RET bool mpi() const { return n_ranks > 1; }
};

// a level's links, and its step within its coarser level's
template<std::size_t dim>
struct Hierarchy<dim>::Level
{
    // neighbours, the map to the coarser level, the level ghost cells (B's touch up region)
    damn::amr::cartesian::Links<dim> links;
    double coarse_t = 0, coarse_dt = 0; // the coarser level's step this level subcycles in
    // its last substep done (last_step): its new level ghosts swapped into the old ones
    bool ghosts_swapped = false;
    // the start of its step (prepare_step): an MHD reflux redoes it from there
    double old_t = 0;
    // its last step's share of its coarser level's step (flux sums' weight); 0 at level 0
    double substep_weight = 0;
    // a new one (Hierarchy::generations) whenever the level's geometry is (re)built: what is
    //  kept per decomposition (boxings, device box lists, launch lists, step clusters) is rebuilt
    //  when it differs. 0: never linked
    std::uint64_t generation = 0;
};

} // namespace plamn::hierarchy

#endif // PLAMN_HIERARCHY_HIERARCHY_HPP
