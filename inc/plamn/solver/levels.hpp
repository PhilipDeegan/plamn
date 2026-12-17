#ifndef PLAMN_SOLVER_LEVELS_HPP
#define PLAMN_SOLVER_LEVELS_HPP

// a level's patch data, made by the model owning the level: its sets laid out on the level's
//  local patches, each patch bound by its place, the level linked to its neighbours and its
//  coarser level as far as the model's resources reach: doc/solver/levels.md

// IWYU pragma: no_forward_declare plamn::hierarchy::Hierarchy
// IWYU pragma: no_forward_declare damn::core::Box
// IWYU pragma: no_include "plamn/core/numerics/boundary_condition/field_boundary_condition.hpp"

#include "plamn/initializer/data_provider.hpp"

#include "plamn/amr/split/splitter.hpp"

#include "plamn/hierarchy/hierarchy.hpp"
#include "plamn/hierarchy/regrid.hpp"
#include "plamn/hierarchy/shape.hpp"

#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/hybrid/patches.hpp"
#include "plamn/solver/mhd/model.hpp"
#include "plamn/solver/models.hpp"

#include "damn/amr/hierarchy.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/neighbours.hpp"
#include "damn/core/geometry/box.hpp" // IWYU pragma: keep (Box)

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>


namespace plamn::solver
{
// what making a level's patches reads: the hierarchy, how boxes become patches, the models, the
//  input's simulation, and per level what the coupling and the external field add to its sets
template<auto opts>
struct LevelMaker
{
    hierarchy::Hierarchy<opts.dimension>& hierarchy;
    hierarchy::Shape<opts.dimension> const& shape;
    Models<opts>& models;
    initializer::Dict const& sim;
    bool syncs    = false; // a hybrid level over an MHD level: the coupling's sync, reflux sets
    bool refluxes = false;
    bool external_field = false, external_field_in_time = false; // an MHD level's
};

// a hybrid level over an MHD level (fixed by the index: max_mhd_level)
template<auto opts>
MKN_KUL_FN_SIG_RET bool over_mhd(Models<opts> const& models, int ln);
// the finest MHD level, a hybrid level over it (fixed by the index: max_mhd_level)
template<auto opts>
MKN_KUL_FN_SIG_RET bool under_hybrid(Models<opts> const& models, int ln);
// the levels from n on gone, with their data; the levels to n made (no data yet)
template<auto opts>
void resize_levels(hierarchy::Hierarchy<opts.dimension>& h, Models<opts>& models, std::size_t n);
// level ln's patch data on hierarchy.boxes's level ln (set), linked
template<auto opts>
void allocate(LevelMaker<opts> const& m, int ln);
// level ln's links: neighbours, the map to the coarser level, its level ghost cells
template<auto opts>
void link(hierarchy::Hierarchy<opts.dimension>& h, Models<opts>& models, int ln);
// the model's sets laid out on level ln's layouts
template<auto opts>
MKN_KUL_FN_SIG_RET auto make_sets(LevelMaker<opts> const& m, auto const& model, int ln,
                                  auto const& layouts);
// a patch of the model on level ln over box; binding: its place in the level's sets, else sets of
//  its own
template<auto opts>
MKN_KUL_FN_SIG_RET auto make_patch(LevelMaker<opts> const& m, auto const& model, int ln,
                                   damn::core::Box<int, opts.dimension> const& box,
                                   auto&&... binding);
// a regrid's patches (hierarchy::regrid): the new ones in the level's sets' free space, else in
//  sets of their own
template<auto opts>
MKN_KUL_FN_SIG_RET auto regrid_make(LevelMaker<opts> const& m, auto const& model, int ln,
                                    auto const& map);

} // namespace plamn::solver

namespace plamn::solver::detail
{
template<auto opts>
void link_mhd(hierarchy::Hierarchy<opts.dimension>& h, Models<opts>& models, int ln);
template<auto opts>
void link_hybrid(hierarchy::Hierarchy<opts.dimension>& h, Models<opts>& models, int ln);
} // namespace plamn::solver::detail

namespace plamn::solver
{

template<auto opts>
bool over_mhd(Models<opts> const& models, int const ln)
{
    if constexpr (Models<opts>::hybrid_on and Models<opts>::mhd_on)
        return ln > 0 and models.is_mhd(static_cast<std::size_t>(ln - 1))
               and !models.is_mhd(static_cast<std::size_t>(ln));
    else
        return false;
}

template<auto opts>
bool under_hybrid(Models<opts> const& models, int const ln)
{
    if constexpr (Models<opts>::hybrid_on and Models<opts>::mhd_on)
        return ln + 1 < models.max_levels and models.is_mhd(static_cast<std::size_t>(ln))
               and !models.is_mhd(static_cast<std::size_t>(ln + 1));
    else
        return false;
}

template<auto opts>
void resize_levels(hierarchy::Hierarchy<opts.dimension>& h, Models<opts>& models,
                   std::size_t const n)
{
    h.levels.resize(n);
    models.truncate(n);
}

template<auto opts>
void allocate(LevelMaker<opts> const& m, int const ln)
{
    auto& h = m.hierarchy;
    resize_levels(h, m.models, static_cast<std::size_t>(ln) + 1);
    m.models.visit(static_cast<std::size_t>(ln), [&](auto& model) {
        // one allocation per set for the level: its local patches laid out, each bound by its
        //  place (allocate makes them in the same order)
        auto const& level = h.boxes.levels[ln];
        using Patch_t     = std::remove_cvref_t<decltype(model)>::Patch_t;
        using Binding     = Patch_t::Binding;
        using Layout_t    = Patch_t::Layout_t;
        std::vector<Layout_t> layouts;
        for (auto const& p : damn::amr::local_patches(level, h.rank))
            layouts.push_back(hierarchy::layout_of<Layout_t>(h, m.shape, ln, p.box));
        auto const sets   = make_sets(m, model, ln, layouts);
        std::size_t index = 0;
        model.levels[ln]  = damn::amr::allocate(level, h.rank, [&](auto const& p) {
            // no local patch: allocate's prototype (Patch{}), with sets of its own
            return make_patch(m, model, ln, p.box,
                              layouts.empty() ? Binding{} : Binding{sets, index++});
        });
    });
    link(h, m.models, ln);
}

template<auto opts>
void link(hierarchy::Hierarchy<opts.dimension>& h, Models<opts>& models, int const ln)
{
    if constexpr (Models<opts>::mhd_on)
        if (models.is_mhd(static_cast<std::size_t>(ln)))
            return detail::link_mhd(h, models, ln);
    if constexpr (Models<opts>::hybrid_on)
        detail::link_hybrid(h, models, ln);
}

template<auto opts>
auto make_sets(LevelMaker<opts> const& m, auto const& model, int const ln, auto const& layouts)
{
    using Model_t = std::remove_cvref_t<decltype(model)>;
    using Patch_t = Model_t::Patch_t;
    if constexpr (is_mhd_model_v<Model_t>)
        return Patch_t::make_sets(model.n_states(), layouts, under_hybrid(m.models, ln),
                                  {m.external_field, m.external_field_in_time});
    else
    {
        auto const over = over_mhd(m.models, ln);
        return Patch_t::make_sets(m.sim, layouts, over, over and m.syncs, over and m.refluxes);
    }
}

template<auto opts>
auto make_patch(LevelMaker<opts> const& m, auto const& model, int const ln,
                damn::core::Box<int, opts.dimension> const& box, auto&&... binding)
{
    using Model_t     = std::remove_cvref_t<decltype(model)>;
    using Patch_t     = Model_t::Patch_t;
    using Layout_t    = Patch_t::Layout_t;
    auto const layout = hierarchy::layout_of<Layout_t>(m.hierarchy, m.shape, ln, box);
    if constexpr (is_mhd_model_v<Model_t>)
    {
        // without a binding: sets of its own, the external field's too
        if constexpr (sizeof...(binding) == 0)
            return std::make_unique<Patch_t>(
                layout, model.n_states(), under_hybrid(m.models, ln),
                typename Patch_t::Binding{make_sets(m, model, ln, std::vector{layout}), 0});
        else
            return std::make_unique<Patch_t>(layout, model.n_states(), under_hybrid(m.models, ln),
                                             std::forward<decltype(binding)>(binding)...);
    }
    else
        return hybrid::make_patch(model, layout, m.sim,
                                  hybrid::surroundings(model, m.hierarchy.boxes, ln, box),
                                  std::forward<decltype(binding)>(binding)...);
}

template<auto opts>
auto regrid_make(LevelMaker<opts> const& m, auto const& model, int const ln, auto const& map)
{
    using Patch_t = std::remove_cvref_t<decltype(model)>::Patch_t;
    using Layout  = Patch_t::Layout_t;
    using Binding = Patch_t::Binding;
    using Sets_t  = Patch_t::Sets_t;

    auto constexpr none = damn::amr::not_local;
    std::vector<Layout> layouts;
    std::vector<std::size_t> place(map.new_local.size(), none); // its index in layouts
    for (std::size_t d = 0; d < map.new_local.size(); ++d)
        if (map.kept[d] == none)
        {
            place[d] = layouts.size();
            layouts.push_back(
                hierarchy::layout_of<Layout>(m.hierarchy, m.shape, ln, map.new_local[d].box));
        }

    // the new patches in the level's sets' free space (the old patches' slices are read while
    //  the regrid makes the new ones), else in sets of their own
    std::shared_ptr<Sets_t> sets;
    if (auto const it = model.levels.find(ln);
        it != model.levels.end() and !it->second.data.empty())
        sets = it->second.data[0]->binding_.sets;
    std::vector<std::size_t> slots;
    std::shared_ptr<Sets_t> apart;
    if (!layouts.empty())
    {
        if (auto placed = sets ? sets->place(layouts) : std::nullopt)
            slots = std::move(*placed);
        else
        {
            apart = make_sets(m, model, ln, layouts);
            for (std::size_t i = 0; i < layouts.size(); ++i)
                slots.push_back(i);
        }
    }
    auto const into = apart ? apart : sets;
    return hierarchy::RegridMake{[m, &model, ln, &map, place = std::move(place),
                                  slots = std::move(slots), into](auto const& p) {
                                     for (std::size_t d = 0; d < map.new_local.size(); ++d)
                                         if (place[d] != none and map.new_local[d].box == p.box)
                                             return make_patch(m, model, ln, p.box,
                                                               Binding{into, slots[place[d]]});
                                     return make_patch(m, model, ln, p.box, Binding{});
                                 },
                                 sets};
}

} // namespace plamn::solver

namespace plamn::solver::detail
{

// the level's neighbours, as far as its fields reach outside a patch: ghosts plus primal nodes;
//  to the coarser level, as far as a refined ghost's stencil reaches
template<auto opts>
void link_mhd(hierarchy::Hierarchy<opts.dimension>& h, Models<opts>& models, int const ln)
{
    auto constexpr gw = static_cast<std::size_t>(MHDModel<opts>::Patch_t::field_ghost_width);
    hierarchy::link(h, models, ln, {.same = gw + 1, .coarser = gw + 1 + 4, .ghosts = gw});
}

// the level's neighbours, as far as any resource reaches outside its patch: field ghosts plus
//  primal nodes, or particle ghosts; to the coarser level: as far as a refined field ghost's
//  stencil, or a split particle's parent, reaches
template<auto opts>
void link_hybrid(hierarchy::Hierarchy<opts.dimension>& h, Models<opts>& models, int const ln)
{
    using Patch_t        = HybridModel<opts>::Patch_t;
    using Splitter_t     = HybridModel<opts>::Splitter_t;
    auto constexpr pgw   = static_cast<std::size_t>(Patch_t::particle_ghost_width);
    auto constexpr gw    = static_cast<std::size_t>(Patch_t::field_ghost_width);
    auto constexpr split = static_cast<std::size_t>(amr::splitBoxGrowth<Splitter_t>());
    auto constexpr reach = std::max(gw + 1, pgw);
    hierarchy::link(h, models, ln, {.same = reach, .coarser = reach + 2 * split + 4, .ghosts = gw});
}

} // namespace plamn::solver::detail

#endif // PLAMN_SOLVER_LEVELS_HPP
