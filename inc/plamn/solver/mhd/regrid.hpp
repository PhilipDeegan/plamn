#ifndef PLAMN_SOLVER_MHD_REGRID_HPP
#define PLAMN_SOLVER_MHD_REGRID_HPP

// an MHD level's data after its patches moved to their new boxes (damn::mpi::regrid_level) and the
//  level was relinked: the advanced state kept where the old level was, refined from the coarser
//  level elsewhere (B divergence free there), then its ghosts

// IWYU pragma: no_forward_declare damn::core::Box
// IWYU pragma: no_include "damn/core/geometry/coordinates.hpp"
// IWYU pragma: no_include "plamn/core/numerics/boundary_condition/field_boundary_condition.hpp"
// IWYU pragma: no_include "damn/core/data/tiles/tile_padding.hpp"

#include "plamn/amr/level_pairs.hpp"
#include "plamn/amr/refine.hpp"

#include "plamn/solver/mhd/level.hpp"
#include "plamn/solver/mhd/model.hpp"

#include "damn/amr/level_data.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/masked.hpp"
#include "damn/amr/untiled.hpp"
#include "damn/core/geometry/box.hpp" // IWYU pragma: keep (Box: the others forward declare it)

#include <cstddef>
#include <format>
#include <string>
#include <vector>


namespace plamn::solver::mhd
{
// old_cells: where the level was (its data moved there; the rest is new)
template<auto opts>
void regridded(MHDLevel<opts> level,
               std::vector<damn::core::Box<int, opts.dimension>> const& old_cells, double t);



template<auto opts>
void regridded(MHDLevel<opts> level,
               std::vector<damn::core::Box<int, opts.dimension>> const& old_cells, double const t)
{
    using damn::amr::LevelRegion;
    using Patch_t     = MHDModel<opts>::Patch_t;
    auto constexpr gw = Patch_t::field_ghost_width;
    using MaskedField = damn::amr::Masked<amr::FieldRefiner, opts.dimension>;
    MaskedField const masked{{}, &old_cells};
    std::vector<damn::amr::LevelPair> pairs{{"rho", "rho", ""}, {"Etot", "Etot", ""}};
    for (auto const& p : amr::vector_pairs("rhoV", "rhoV"))
        pairs.push_back(p);
    level.refine(masked, LevelRegion::Interior, pairs);
    level.refine(masked, LevelRegion::Interior, amr::vector_pairs("B", "B"));
    auto& ld      = level.data();
    auto const dx = level.mesh_size();
    for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
    {
        auto const cells = ld.patches[i].box;
        damn::amr::with_untiled_resources<gw>(ld.data[i]->states[0].B.grids, [&](auto const& B) {
            for (auto const& region : masked.uncovered(cells, [](auto const& b) { return b; }))
                amr::divergence_free_touch_up(B, cells, region, dx);
        });
    }
    level.fill_state_ghosts(0, t);
}

} // namespace plamn::solver::mhd

#endif // PLAMN_SOLVER_MHD_REGRID_HPP
