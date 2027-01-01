#ifndef PLAMN_SOLVER_HYBRID_REGRID_HPP
#define PLAMN_SOLVER_HYBRID_REGRID_HPP

// a hybrid level's data after its patches moved to their new boxes (damn::mpi::regrid_level) and
//  the level was relinked: what the new cells take from the coarser level, its ghosts, moments and
//  closure state again

// IWYU pragma: no_forward_declare damn::core::Box
// IWYU pragma: no_include "damn/core/geometry/coordinates.hpp"
// IWYU pragma: no_include "plamn/core/numerics/boundary_condition/field_boundary_condition.hpp"
// IWYU pragma: no_include "damn/core/data/tiles/tile_padding.hpp"

#include "plamn/amr/level_pairs.hpp"
#include "plamn/amr/refine.hpp"

#include "plamn/solver/hybrid/electron/closures.hpp"
#include "plamn/solver/hybrid/initialize.hpp"
#include "plamn/solver/hybrid/level.hpp"
#include "plamn/solver/hybrid/level_steps.hpp"
#include "plamn/solver/hybrid/model.hpp"

#include "damn/amr/copy_dao.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/masked.hpp"
#include "damn/amr/untiled.hpp"
#include "damn/core/geometry/box.hpp" // IWYU pragma: keep (Box: the others forward declare it)

#include <cstddef>
#include <format>
#include <string>


namespace plamn::solver::hybrid
{
// old_cells: where the level was (its data moved there; the rest is new). moved: a rebalance (no
//  new cells: every field, ghosts included, and the old level ghosts were moved)
template<auto opts>
void regridded(HybridModel<opts>& model, HybridLevel<opts> level,
               std::vector<damn::core::Box<int, opts.dimension>> const& old_cells, double t,
               bool moved);
} // namespace plamn::solver::hybrid

namespace plamn::solver::hybrid::detail
{
// a rebalance: the copies of a level ghost the owner's alone, the moments again
template<auto opts>
void rebalanced(HybridModel<opts>& model, HybridLevel<opts> level);
} // namespace plamn::solver::hybrid::detail

namespace plamn::solver::hybrid
{

template<auto opts>
void regridded(HybridModel<opts>& model, HybridLevel<opts> level,
               std::vector<damn::core::Box<int, opts.dimension>> const& old_cells, double const t,
               bool const moved)
{
    using Patch_t    = HybridModel<opts>::Patch_t;
    using Splitter_t = HybridModel<opts>::Splitter_t;
    using damn::amr::LevelRegion;
    auto constexpr gw = Patch_t::field_ghost_width;
    if (moved)
        return detail::rebalanced(model, level);

    // the new cells from the coarser level: B divergence free, E, the domain particles split
    using MaskedField = damn::amr::Masked<amr::FieldRefiner, opts.dimension>;
    MaskedField const masked_field{{}, &old_cells};
    level.refine(masked_field, LevelRegion::Interior, amr::vector_pairs("EM_B", "EM_B"));
    auto& ld = level.data();
    for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
    {
        auto& patch      = *ld.data[i];
        auto const cells = ld.patches[i].box;
        damn::amr::with_untiled_resources<gw>(
            patch.emB, [&](auto const& B) { // tiled: untiled copies
                for (auto const& region :
                     masked_field.uncovered(cells, [](auto const& b) { return b; }))
                    amr::divergence_free_touch_up(B, cells, region, level.mesh_size());
            });
    }
    level.refine(masked_field, LevelRegion::Interior, amr::vector_pairs("EM_E", "EM_E"));
    level.per_patch([](auto& patch) {
        for (auto& pop : patch.ions)
        {
            pop.patchGhostParticles().clear();
            pop.levelGhostParticles().clear();
            pop.levelGhostParticlesOld().clear();
            pop.levelGhostParticlesNew().clear();
        }
    });
    using MaskedSplit  = damn::amr::Masked<amr::ParticleSplitter<Splitter_t>, opts.dimension>;
    auto const& routes = *model.particle_routes;
    level.refine(MaskedSplit{{}, &old_cells}, LevelRegion::Interior, routes.interior_splits);

    // ghosts: patch ghosts from the new neighbours, level ghosts from the coarser level now
    level.fill_magnetic_ghosts("EM_B", t);
    level.fill_electric_ghosts("EM_E", t);
    level.refine(amr::ParticleSplitter<Splitter_t>{}, LevelRegion::LevelGhosts,
                 routes.old_ghost_splits);
    own_level_ghosts(level, /*new_ghosts=*/false);
    level.per_patch([](auto& patch) {
        for (auto& pop : patch.ions)
            pop.levelGhostParticles() = pop.levelGhostParticlesOld();
    });
    sort_refined_particles(model, level);

    // the moments deposited again from the particles moved and split (domain and old level
    //  ghosts: the last deposit of a step's end), the totals under a finer level coarsened again
    //  once the hierarchy is regridded (the Simulator's rebuild_moments_)
    refined_moments(model, level);
    level.copy(damn::amr::fill_ghosts, "IonPopMoments");
    // the closure's state: its own where the old level was, the coarser level's on the new cells
    refine_state_level(model, level, masked_field, t);
}

} // namespace plamn::solver::hybrid

namespace plamn::solver::hybrid::detail
{

template<auto opts>
void rebalanced(HybridModel<opts>& model, HybridLevel<opts> level)
{
    level.per_patch([](auto& patch) {
        for (auto& pop : patch.ions)
        {
            pop.patchGhostParticles().clear();
            pop.levelGhostParticlesNew().clear();
        }
    });
    own_level_ghosts(level, /*new_ghosts=*/false);
    level.per_patch([](auto& patch) {
        for (auto& pop : patch.ions)
            pop.levelGhostParticles() = pop.levelGhostParticlesOld();
    });
    sort_refined_particles(model, level);
    refined_moments(model, level);
    level.copy(damn::amr::fill_ghosts, "IonPopMoments");
}

} // namespace plamn::solver::hybrid::detail

#endif // PLAMN_SOLVER_HYBRID_REGRID_HPP
