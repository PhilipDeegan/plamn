#ifndef PLAMN_HIERARCHY_GHOSTS_HPP
#define PLAMN_HIERARCHY_GHOSTS_HPP

// a hierarchy's ghosts filled: patch borders, level ghosts from the coarser level, B's level
//  ghosts made divergence free (the debug check that they are set, the physical boundaries:
//  damn/amr/unset_values.hpp, damn/amr/physical_boundary.hpp)

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy

#include "plamn/amr/refine.hpp"

#include "plamn/hierarchy/transfers.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/copy_dao.hpp"
#include "damn/amr/field_resource.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/leases.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/untiled.hpp"

#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>


namespace plamn::hierarchy
{
// key's ghosts on level ln: its patches' borders, then (ln > 0) its level ghosts refined from
//  level ln - 1 at t by pairs_of()'s pairs (built only then)
template<std::size_t dim>
void fill_ghosts(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t ln,
                 std::string const& key, double t, auto&& pairs_of);
// a vector field's (key_x, _y, _z) level ghost cells made divergence free, after their refine
template<std::size_t dim>
void touch_up_level_ghosts(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t ln,
                           std::string const& key);
} // namespace plamn::hierarchy

namespace plamn::hierarchy
{
template<std::size_t dim>
void fill_ghosts(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t const ln,
                 std::string const& key, double const t, auto&& pairs_of)
{
    copy(h, models, ln, damn::amr::fill_ghosts, key);
    if (ln > 0)
        refine(h, models, ln, amr::FieldRefiner{}, damn::amr::LevelRegion::LevelGhosts, pairs_of(),
               damn::amr::cartesian::alpha(h, ln, t));
}

template<std::size_t dim>
void touch_up_level_ghosts(damn::amr::cartesian::Hierarchy<dim>& h, auto& models,
                           std::size_t const ln, std::string const& key)
{
    auto& l       = h.levels[ln];
    auto const dx = damn::amr::mesh_size(h.boxes, static_cast<int>(ln));
    models.visit(ln, [&](auto& model) {
        using Patch_t  = std::remove_cvref_t<decltype(model)>::Patch_t;
        using Resource = damn::amr::FieldResource<damn::amr::resource_field_t<Patch_t>,
                                                  Patch_t::field_ghost_width>;
        auto& ld       = model.levels[static_cast<int>(ln)];
        // tiled B: touched up on its untiled temporaries, written back into the tiles
        static thread_local std::vector<std::string> names;
        names.assign({key + "_x", key + "_y", key + "_z"});
        damn::amr::Leases leases;
        leases.add(ld, names, damn::amr::Lease::fill);
        // a patch's own B over its own level ghost cells
        static thread_local std::vector<amr::TouchUpPatch<Resource, dim>> patches;
        patches.clear();
        for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
        {
            auto& patch    = patches.emplace_back();
            std::size_t nb = 0;
            for (auto const& name : names)
                damn::amr::with_resource(ld.data[i], name, [&](auto& r) {
                    if constexpr (std::is_same_v<std::decay_t<decltype(r)>, Resource>)
                        patch.B[nb++] = r;
                });
            if (nb != 3) // a resource of another type than resource_field's
                throw std::runtime_error("plamn: touch_up_level_ghosts found no " + key);
            auto const& regions = l.links.level_ghost_cells[i];
            patch.cells         = ld.patches[i].box;
            patch.regions       = {regions.data(), regions.size()};
        }
        amr::divergence_free_touch_up(std::span{patches}, dx);
    });
}

} // namespace plamn::hierarchy

#endif // PLAMN_HIERARCHY_GHOSTS_HPP
