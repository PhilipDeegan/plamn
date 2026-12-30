#ifndef PLAMN_HIERARCHY_GHOSTS_HPP
#define PLAMN_HIERARCHY_GHOSTS_HPP

// a hierarchy's ghosts: filled (patch borders, level ghosts from the coarser level), B's level
//  ghosts made divergence free, the debug check that they are set, the physical boundaries

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy
// IWYU pragma: no_forward_declare damn::core::Point
// IWYU pragma: no_forward_declare damn::core::Box
// first_unset's ghost_box / domain_box / value are found by ADL on the resource: none of these
// IWYU pragma: no_include "damn/amr/cell_items.hpp"
// IWYU pragma: no_include "damn/core/geometry/coordinates.hpp"
// IWYU pragma: no_include "plamn/core/data/particles/mutators/tiled.hpp"
// IWYU pragma: no_include "plamn/core/data/particles/particle_translation_tracking.hpp"
// IWYU pragma: no_include "damn/core/data/tiles/tile_padding.hpp"

#include "plamn/amr/refine.hpp"

#include "plamn/hierarchy/transfers.hpp"

#include "damn/amr/box_data.hpp"
#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/copy_dao.hpp"
#include "damn/amr/field_resource.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/leases.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/physical_boundary.hpp"
#include "damn/amr/untiled.hpp"
#include "damn/core/def.hpp"
#include "damn/core/geometry/box_spans.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <initializer_list>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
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
// DAMN_DEBUG: throws at a point of a vector field's ghost boxes nothing set (NaN) in ld, level
//  ln's data (where: the caller, for the message); only: those patches (a copy over a subgraph
//  fills its destinations' only), none: all
template<std::size_t dim>
void check_set(damn::amr::cartesian::Hierarchy<dim> const& h, auto& ld, std::size_t ln,
               std::string const& key, std::string const& where,
               std::vector<std::size_t> const* only = nullptr);
// fn(patch, its physical boundary regions) for the patches of ld (level ln) that have any
template<std::size_t dim>
void physical_boundaries(damn::amr::cartesian::Hierarchy<dim> const& h, auto& ld, std::size_t ln,
                         auto&& fn);

} // namespace plamn::hierarchy

namespace plamn::hierarchy::detail
{
// the first point of a field resource's ghost box that is NaN (nothing filled it), points
//  past a non periodic domain boundary skipped; std::nullopt for other resources
template<typename Resource, std::size_t dim>
MKN_KUL_FN_SIG_RET std::optional<damn::core::Point<int, dim>>
first_unset(Resource const& r, damn::core::Box<int, dim> const& cells,
            damn::core::Box<int, dim> const& domain, std::array<bool, dim> const& periodic);
} // namespace plamn::hierarchy::detail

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

template<std::size_t dim>
void check_set(damn::amr::cartesian::Hierarchy<dim> const& h, auto& ld, std::size_t const ln,
               std::string const& key, std::string const& where,
               std::vector<std::size_t> const* const only)
{
    if constexpr (!DAMN_DEBUG)
        return;
    auto const domain = damn::amr::level_domain(h.boxes, static_cast<int>(ln));
    damn::amr::Leases leases; // tiled fields: checked on untiled temporaries
    leases.add(ld, {key + "_x", key + "_y", key + "_z"}, damn::amr::Lease::read);
    auto const n = only ? only->size() : damn::amr::size(ld);
    for (std::size_t k = 0; k < n; ++k)
        for (auto const i = only ? (*only)[k] : k; auto const* c : {"_x", "_y", "_z"})
            damn::amr::with_resource(ld.data[i], key + c, [&](auto const& r) {
                auto const& cells = ld.patches[i].box;
                auto const at     = detail::first_unset(r, cells, domain, h.boxes.periodic);
                if (!at)
                    return;
                std::stringstream ss;
                ss << "plamn Simulator (" << where << "): " << key << c << " unset at " << *at
                   << " of level " << ln << " patch " << cells;
                throw std::runtime_error(ss.str());
            });
}

template<std::size_t dim>
void physical_boundaries(damn::amr::cartesian::Hierarchy<dim> const& h, auto& ld,
                         std::size_t const ln, auto&& fn)
{
    using Patch_t     = detail::patch_of_t<decltype(ld)>;
    auto constexpr gw = Patch_t::field_ghost_width;
    for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
    {
        auto regions = damn::amr::physical_boundary_regions(h.boxes, static_cast<int>(ln),
                                                            ld.patches[i].box, gw);
        if (!regions.empty())
            fn(*ld.data[i], std::move(regions));
    }
}

} // namespace plamn::hierarchy

namespace plamn::hierarchy::detail
{
template<typename Resource, std::size_t dim>
std::optional<damn::core::Point<int, dim>>
first_unset(Resource const& r, damn::core::Box<int, dim> const& cells,
            damn::core::Box<int, dim> const& domain, std::array<bool, dim> const& periodic)
{
    if constexpr (!damn::amr::BoxData<Resource, dim>)
        return std::nullopt;
    else
    {
        auto box          = ghost_box(r, cells);
        auto const inside = domain_box(r, domain);
        for (std::size_t d = 0; d < dim; ++d)
        {
            if (periodic[d])
                continue;
            box.lower[d] = std::max(box.lower[d], inside.lower[d]);
            box.upper[d] = std::min(box.upper[d], inside.upper[d]);
        }
        std::optional<damn::core::Point<int, dim>> at;
        damn::core::for_each_point(box, [&](auto const& p) {
            if (!at and std::isnan(value(r, cells, p)))
                at = p;
        });
        return at;
    }
}

} // namespace plamn::hierarchy::detail

#endif // PLAMN_HIERARCHY_GHOSTS_HPP
