#ifndef PLAMN_SOLVER_LEVELS_HPP
#define PLAMN_SOLVER_LEVELS_HPP

// a level's patch data, made by the model owning the level: its sets laid out on the level's
//  local patches, each patch bound by its place, the level linked to its neighbours and its
//  coarser level as far as the model's resources reach: doc/solver/levels.md

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy
// IWYU pragma: no_forward_declare damn::core::Box
// IWYU pragma: no_include "plamn/core/numerics/boundary_condition/field_boundary_condition.hpp"

#include "plamn/amr/split/splitter.hpp"

#include "plamn/solver/fully_kinetic/model.hpp"
#include "plamn/solver/fully_kinetic/patches.hpp"
#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/hybrid/patches.hpp"
#include "plamn/solver/mhd/model.hpp"
#include "plamn/solver/models.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/level_regrid.hpp"
#include "damn/amr/neighbours.hpp"
#include "damn/core/data/clusters.hpp"
#include "damn/core/geometry/box.hpp" // IWYU pragma: keep (Box)

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <memory>
#include <optional>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::amr::cartesian
{
struct Reach;
} // namespace damn::amr::cartesian

namespace plamn::input
{
struct Simulation;
} // namespace plamn::input


namespace plamn::solver
{
// what making a level's patches reads: the hierarchy, how boxes become patches, the models, the
//  input's simulation, and per level what the coupling and the external field add to its sets
template<auto opts>
struct LevelMaker
{
    damn::amr::cartesian::Hierarchy<opts.dimension>& hierarchy;
    damn::amr::cartesian::Shape<opts.dimension> const& shape;
    Models<opts>& models;
    input::Simulation const& sim;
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
void resize_levels(damn::amr::cartesian::Hierarchy<opts.dimension>& h, Models<opts>& models,
                   std::size_t n);
// level ln's patch data on hierarchy.boxes's level ln (set), linked
template<auto opts>
void allocate(LevelMaker<opts> const& m, int ln);
// level ln's links: neighbours, the map to the coarser level, its level ghost cells
template<auto opts>
void link(damn::amr::cartesian::Hierarchy<opts.dimension>& h, Models<opts>& models, int ln);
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
// a regrid's patches (damn::mpi::regrid_level): the new ones in their cluster's sets' free space,
// else in
//  sets of their own
template<auto opts>
MKN_KUL_FN_SIG_RET auto regrid_make(LevelMaker<opts> const& m, auto const& model, int ln,
                                    auto const& map);

} // namespace plamn::solver

namespace plamn::solver::detail
{
template<auto opts>
void link_mhd(damn::amr::cartesian::Hierarchy<opts.dimension>& h, Models<opts>& models, int ln);
template<auto opts>
void link_hybrid(damn::amr::cartesian::Hierarchy<opts.dimension>& h, Models<opts>& models, int ln);
template<auto opts>
void link_fk(damn::amr::cartesian::Hierarchy<opts.dimension>& h, Models<opts>& models, int ln);
// level ln's links for its model's patches, reach the model's (damn::amr::cartesian::link)
template<auto opts>
void link_patches(damn::amr::cartesian::Hierarchy<opts.dimension>& h, Models<opts>& models, int ln,
                  damn::amr::cartesian::Reach const& reach);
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
void resize_levels(damn::amr::cartesian::Hierarchy<opts.dimension>& h, Models<opts>& models,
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
        using Key         = damn::core::ClusterKey<opts.dimension>;
        // per storage key (a cluster's patches, damn::core::storage_key) its layouts, then its sets
        std::vector<Key> keys;
        std::vector<std::vector<Layout_t>> layouts;
        std::vector<std::pair<std::size_t, std::size_t>> place; // a local patch's (group, slot)
        for (auto const& p : damn::amr::local_patches(level, h.rank))
        {
            auto const key = damn::core::storage_key(&m.shape.clusters, p.box);
            auto it        = std::ranges::find(keys, key);
            if (it == keys.end())
            {
                it = keys.insert(keys.end(), key);
                layouts.emplace_back();
            }
            auto const g = static_cast<std::size_t>(it - keys.begin());
            place.emplace_back(g, layouts[g].size());
            layouts[g].push_back(damn::amr::cartesian::layout_of<Layout_t>(h, m.shape, ln, p.box));
        }
        std::vector<std::shared_ptr<typename Patch_t::Sets_t>> sets;
        for (auto const& group : layouts)
            sets.push_back(make_sets(m, model, ln, group));
        // the patches at once (fan_out's tasks): each reads the level's sets and writes its own
        //  slot of them
        model.levels[ln] = damn::amr::allocate_concurrently(
            level, h.rank, [&](std::size_t const i, auto const& p) {
                // no local patch: allocate's prototype (Patch{}), with sets of its own
                if (place.empty())
                    return make_patch(m, model, ln, p.box, Binding{});
                auto const [g, slot] = place[i];
                return make_patch(m, model, ln, p.box, Binding{sets[g], slot});
            });
    });
    link(h, m.models, ln);
}

template<auto opts>
void link(damn::amr::cartesian::Hierarchy<opts.dimension>& h, Models<opts>& models, int const ln)
{
    if constexpr (Models<opts>::mhd_on)
        if (models.is_mhd(static_cast<std::size_t>(ln)))
            return detail::link_mhd(h, models, ln);
    if constexpr (Models<opts>::hybrid_on)
        detail::link_hybrid(h, models, ln);
    if constexpr (Models<opts>::fk_on)
        detail::link_fk(h, models, ln);
}

template<auto opts>
auto make_sets(LevelMaker<opts> const& m, auto const& model, int const ln, auto const& layouts)
{
    using Model_t = std::remove_cvref_t<decltype(model)>;
    using Patch_t = Model_t::Patch_t;
    if constexpr (is_mhd_model_v<Model_t>)
        return Patch_t::make_sets(model.n_states(), layouts, under_hybrid(m.models, ln),
                                  {m.external_field, m.external_field_in_time});
    else if constexpr (is_fk_model_v<Model_t>)
        return Patch_t::make_sets(m.sim, model.species, layouts);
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
    auto const layout = damn::amr::cartesian::layout_of<Layout_t>(m.hierarchy, m.shape, ln, box);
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
    else if constexpr (is_fk_model_v<Model_t>)
    {
        auto const around = fully_kinetic::surroundings(model, m.hierarchy.boxes, ln, box);
        if constexpr (sizeof...(binding) == 0)
            return fully_kinetic::make_patch(
                model, layout, m.sim, around,
                typename Patch_t::Binding{make_sets(m, model, ln, std::vector{layout}), 0});
        else
            return fully_kinetic::make_patch(model, layout, m.sim, around,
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
            layouts.push_back(damn::amr::cartesian::layout_of<Layout>(m.hierarchy, m.shape, ln,
                                                                      map.new_local[d].box));
        }

    // per storage key (damn::core::storage_key: a cluster's): the new patches in its sets' free
    // space
    //  (the old patches' slices are read while the regrid makes the new ones), else in sets of
    //  their own, taken in by the settle when the cluster had sets
    using Key      = damn::core::ClusterKey<opts.dimension>;
    auto const& sc = m.shape.clusters;
    using Settle   = damn::amr::RegridSettle<Sets_t>;
    std::vector<Key> keys;
    std::vector<Settle> settles; // per key
    if (auto const it = model.levels.find(ln); it != model.levels.end())
        for (std::size_t i = 0; i < it->second.data.size(); ++i)
            if (auto const& s = it->second.data[i]->binding_.sets;
                s and std::ranges::find(settles, s, &Settle::sets) == settles.end())
            {
                keys.push_back(damn::core::storage_key(&sc, it->second.patches[i].box));
                settles.push_back({s, nullptr});
            }
    std::vector<std::vector<std::size_t>> of(keys.size()); // per key its new patches (place)
    for (std::size_t d = 0; d < map.new_local.size(); ++d)
        if (place[d] != none)
        {
            auto const key = damn::core::storage_key(&sc, map.new_local[d].box);
            auto it        = std::ranges::find(keys, key);
            if (it == keys.end())
            {
                it = keys.insert(keys.end(), key);
                settles.push_back({});
                of.emplace_back();
            }
            of[static_cast<std::size_t>(it - keys.begin())].push_back(place[d]);
        }
    std::vector<std::shared_ptr<Sets_t>> into(layouts.size());
    std::vector<std::size_t> slots(layouts.size());
    for (std::size_t k = 0; k < keys.size(); ++k)
    {
        if (of[k].empty())
            continue;
        std::vector<Layout> group;
        for (auto const n : of[k])
            group.push_back(layouts[n]);
        auto& s     = settles[k];
        auto placed = s.sets ? s.sets->place(group) : std::nullopt;
        if (!placed)
        {
            s.apart = make_sets(m, model, ln, group);
            placed.emplace();
            for (std::size_t i = 0; i < group.size(); ++i)
                placed->push_back(i);
        }
        for (std::size_t i = 0; i < of[k].size(); ++i)
        {
            into[of[k][i]]  = s.apart ? s.apart : s.sets;
            slots[of[k][i]] = (*placed)[i];
        }
    }
    std::erase_if(settles, [](auto const& s) { return !s.sets; }); // a new cluster's: kept apart
    return damn::amr::RegridMake{[m, &model, ln, &map, place = std::move(place),
                                  into = std::move(into), slots = std::move(slots)](auto const& p) {
                                     for (std::size_t d = 0; d < map.new_local.size(); ++d)
                                         if (place[d] != none and map.new_local[d].box == p.box)
                                             return make_patch(
                                                 m, model, ln, p.box,
                                                 Binding{into[place[d]], slots[place[d]]});
                                     return make_patch(m, model, ln, p.box, Binding{});
                                 },
                                 std::move(settles)};
}

} // namespace plamn::solver

namespace plamn::solver::detail
{

// the level's neighbours, as far as its fields reach outside a patch: ghosts plus primal nodes;
//  to the coarser level, as far as a refined ghost's stencil reaches
template<auto opts>
void link_mhd(damn::amr::cartesian::Hierarchy<opts.dimension>& h, Models<opts>& models,
              int const ln)
{
    auto constexpr gw = static_cast<std::size_t>(MHDModel<opts>::Patch_t::field_ghost_width);
    link_patches(h, models, ln, {.same = gw + 1, .coarser = gw + 1 + 4, .ghosts = gw});
}

// the level's neighbours, as far as any resource reaches outside its patch: field ghosts plus
//  primal nodes, or particle ghosts; to the coarser level: as far as a refined field ghost's
//  stencil, or a split particle's parent, reaches
template<auto opts>
void link_hybrid(damn::amr::cartesian::Hierarchy<opts.dimension>& h, Models<opts>& models,
                 int const ln)
{
    using Patch_t        = HybridModel<opts>::Patch_t;
    using Splitter_t     = HybridModel<opts>::Splitter_t;
    auto constexpr pgw   = static_cast<std::size_t>(Patch_t::particle_ghost_width);
    auto constexpr gw    = static_cast<std::size_t>(Patch_t::field_ghost_width);
    auto constexpr split = static_cast<std::size_t>(amr::splitBoxGrowth<Splitter_t>());
    auto constexpr reach = std::max(gw + 1, pgw);
    link_patches(h, models, ln, {.same = reach, .coarser = reach + 2 * split + 4, .ghosts = gw});
}

// the level's neighbours, as far as any resource reaches outside its patch: field ghosts plus
//  primal nodes, or particle ghosts (one level: no coarser to reach, the hybrid model's reach
//  kept for when it has one)
template<auto opts>
void link_fk(damn::amr::cartesian::Hierarchy<opts.dimension>& h, Models<opts>& models, int const ln)
{
    using Patch_t        = FKModel<opts>::Patch_t;
    auto constexpr pgw   = static_cast<std::size_t>(Patch_t::particle_ghost_width);
    auto constexpr gw    = static_cast<std::size_t>(Patch_t::field_ghost_width);
    auto constexpr reach = std::max(gw + 1, pgw);
    link_patches(h, models, ln, {.same = reach, .coarser = reach + 4, .ghosts = gw});
}

template<auto opts>
void link_patches(damn::amr::cartesian::Hierarchy<opts.dimension>& h, Models<opts>& models,
                  int const ln, damn::amr::cartesian::Reach const& reach)
{
    auto const l = static_cast<std::size_t>(ln);
    models.visit(
        l, [&](auto& model) { damn::amr::cartesian::link(h, l, model.levels[ln].patches, reach); });
}

} // namespace plamn::solver::detail

#endif // PLAMN_SOLVER_LEVELS_HPP
