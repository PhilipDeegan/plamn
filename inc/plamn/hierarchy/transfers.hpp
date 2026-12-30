#ifndef PLAMN_HIERARCHY_TRANSFERS_HPP
#define PLAMN_HIERARCHY_TRANSFERS_HPP

// the transfers of the models' data (solver::Models, given) across a hierarchy: within a level
//  (copy) and between levels (refine, coarsen), MPI when there are ranks. Tiled fields on leased
//  untiled temporaries (damn/amr/leases.hpp)

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy

#include "plamn/amr/particle_access.hpp"

#include "plamn/solver/coupling_names.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/copy.hpp"
#include "damn/amr/copy_dao.hpp"
#include "damn/amr/field_access.hpp"
#include "damn/amr/inter_level.hpp"
#include "damn/amr/leases.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/neighbours.hpp"
#include "damn/amr/untiled.hpp"
#include "damn/mpi/copy.hpp"
#include "damn/mpi/inter_level.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <any>
#include <cstddef>
#include <format>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <typeindex>
#include <utility>
#include <vector>

namespace plamn::hierarchy
{
// level ln's patches' borders, ghosts...: how (damn::amr's copy operations) for key's resources
template<std::size_t dim>
void copy(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t ln, auto how,
          std::string const& key);
// a hybrid model's particle arrays, by the route's pairs (the plan) and accessors
template<std::size_t dim, amr::ParticleRoute Copies>
void copy(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t ln, auto how,
          Copies const& copies);
// body(pairs, access, ld) for key's resources (or the route's particle arrays) on level ln, leased
//  while it runs: a copy made by the caller (copy's, or a damn::mpi::Copy in flight)
void with_copy(auto& models, std::size_t ln, auto how, std::string const& key, auto&& body);
template<amr::ParticleRoute Copies>
void with_copy(auto& models, std::size_t ln, auto how, Copies const& copies, auto&& body);
// from level ln - 1 into level ln
template<std::size_t dim>
void refine(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t ln, auto const& op,
            damn::amr::LevelRegion region, std::vector<damn::amr::LevelPair> const& pairs,
            double alpha = 0);
// from level ln - 1 into level ln: a hybrid model's particle arrays, by the route's accessors
//  (both levels are hybrid: particles are split from hybrid levels only)
template<std::size_t dim, amr::ParticleRoute Refines>
void refine(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t ln, auto const& op,
            damn::amr::LevelRegion region, Refines const& refines);
// from level ln onto level ln - 1
template<std::size_t dim>
void coarsen(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t ln, auto const& op,
             std::vector<damn::amr::LevelPair> const& pairs);
// level ln's place at t in its coarser level's step (old data: 0, new: 1); 1 when no coarser step
//  is in progress (initialization, regrid): the coarser level's data now
template<std::size_t dim>
MKN_KUL_FN_SIG_RET double alpha(damn::amr::cartesian::Hierarchy<dim> const& h, std::size_t ln,
                                double t);
// level ln's substeps in its coarser level's step (ln from 1): the input's time_ratio when given,
//  else the refinement ratio to the level's power (Hierarchy::time_ratio_powers: 1 between MHD
//  levels without Hall, 2 where whistlers are, dt ~ dx^2)
template<std::size_t dim>
MKN_KUL_FN_SIG_RET int time_ratio(damn::amr::cartesian::Hierarchy<dim> const& h, std::size_t ln);
// every level's (index ln; level 0's 1)
template<std::size_t dim>
MKN_KUL_FN_SIG_RET std::vector<int> time_ratios(damn::amr::cartesian::Hierarchy<dim> const& h);
} // namespace plamn::hierarchy


namespace plamn::hierarchy::detail
{
// a level data's patch type; either level of a pair tiled (their schedules go by name)
template<typename LD>
using patch_of_t = std::decay_t<decltype(*std::declval<LD&>().data[0])>;
template<typename FineLD, typename CoarseLD>
inline constexpr bool any_tiled_v = damn::amr::TiledFieldsPatch<patch_of_t<FineLD>>
                                    or damn::amr::TiledFieldsPatch<patch_of_t<CoarseLD>>;
template<typename FineLD, typename CoarseLD>
using level_access_t
    = std::vector<damn::amr::LevelFieldAccess<{.coarse = patch_of_t<CoarseLD>::field_ghost_width,
                                               .fine   = patch_of_t<FineLD>::field_ghost_width}>>;

// untiled field copies by accessors, resolved once per model; tiled patches (leased
//  temporaries) and particles by name
template<typename Model, typename LD, damn::amr::Region region, damn::amr::Arrival arrival>
    requires(region != damn::amr::Region::Leaving and !damn::amr::TiledFieldsPatch<patch_of_t<LD>>)
auto const& copy_access(Model& model, LD& ld, std::string const& key,
                        damn::amr::CopyOp<region, arrival>);
auto const& copy_access(auto&, auto&, std::string const&, auto);

// fn(level ln's data, level ln - 1's), each of its own model: across the model boundary
//  (MHD under hybrid) two patch types, which damn's refine / coarsen take
void with_level_pair(auto& models, std::size_t ln, auto&& fn);

// a fine level's pairs as the coarser level names them: the same model's, its own names; a
//  hybrid level over an MHD one, MHD's (solver/coupling_names.hpp)
auto const& coarse_pairs(auto const&, auto const&, std::vector<damn::amr::LevelPair> const& pairs);
template<typename Fine, typename Coarse>
    requires(!solver::coupling::is_mhd_level_v<Fine> and solver::coupling::is_mhd_level_v<Coarse>)
std::vector<damn::amr::LevelPair> coarse_pairs(Fine const&, Coarse const&,
                                               std::vector<damn::amr::LevelPair> const& pairs);

template<typename FineLD, typename CoarseLD, typename Refines>
    requires(std::is_same_v<patch_of_t<FineLD>, typename Refines::Patch_t>
             and std::is_same_v<patch_of_t<CoarseLD>, typename Refines::Patch_t>)
auto const& particle_access(FineLD&, CoarseLD&, Refines const& refines);
auto const& particle_access(auto&, auto&, auto const&);

// fn(how refine / coarsen reach the pairs' resources): accessors when resolved (untiled
//  fields), else by name; tiled patches by name only (their accessors are not even compiled:
//  a tiled grid has no point access)
template<std::size_t dim, typename FineLD, typename CoarseLD>
    requires any_tiled_v<FineLD, CoarseLD>
void with_level_access(damn::amr::cartesian::Hierarchy<dim>&, FineLD&, CoarseLD&,
                       std::vector<damn::amr::LevelPair> const&, auto&& fn);
template<std::size_t dim, typename FineLD, typename CoarseLD>
    requires(!any_tiled_v<FineLD, CoarseLD>)
void with_level_access(damn::amr::cartesian::Hierarchy<dim>& h, FineLD& fine, CoarseLD& coarse,
                       std::vector<damn::amr::LevelPair> const& pairs, auto&& fn);

// tiled fields: the pairs' names leased on both levels (damn's plans read them on both),
//  the written ones first: fill (refine: the fine ones, coarsen: the coarse ones)
template<typename FineLD, typename CoarseLD>
    requires any_tiled_v<FineLD, CoarseLD>
void lease_level_pairs(damn::amr::Leases& leases, FineLD& fine_ld, CoarseLD& coarse_ld,
                       std::vector<damn::amr::LevelPair> const& pairs, bool refine);
template<typename FineLD, typename CoarseLD>
    requires(!any_tiled_v<FineLD, CoarseLD>)
void lease_level_pairs(damn::amr::Leases&, FineLD&, CoarseLD&,
                       std::vector<damn::amr::LevelPair> const&, bool);

// h's cached accessors of the pairs; null: by name (particle arrays, tiled patches, or no
//  patch of either level here yet)
template<std::size_t dim, typename FineLD, typename CoarseLD>
    requires(!any_tiled_v<FineLD, CoarseLD>)
auto const* level_access(damn::amr::cartesian::Hierarchy<dim>& h, FineLD& fine, CoarseLD& coarse,
                         std::vector<damn::amr::LevelPair> const& pairs);
} // namespace plamn::hierarchy::detail


namespace plamn::hierarchy
{
void with_copy(auto& models, std::size_t const ln, auto const how, std::string const& key,
               auto&& body)
{
    models.visit(ln, [&](auto& model) {
        auto const& resources = model.resources.at(key);
        auto& ld              = model.levels[static_cast<int>(ln)];
        static thread_local std::vector<std::string> dst, src; // read by the leases only
        dst.clear(), src.clear();
        for (auto const& r : resources)
            dst.push_back(r.dst), src.push_back(r.src);
        damn::amr::Leases leases;
        leases.add(ld, dst, damn::amr::lease_of<std::decay_t<decltype(how)>>()); // first: dst wins
        leases.add(ld, src, damn::amr::Lease::read);
        body(resources, detail::copy_access(model, ld, key, how), ld);
    });
}

template<amr::ParticleRoute Copies>
void with_copy(auto& models, std::size_t const ln, auto const how, Copies const& copies,
               auto&& body)
{
    auto& ld = models.hybrid.levels[static_cast<int>(ln)];
    static thread_local std::vector<std::string> dst, src; // read by the leases only
    dst.clear(), src.clear();
    for (auto const& r : copies.pairs)
        dst.push_back(r.dst), src.push_back(r.src);
    damn::amr::Leases leases;
    leases.add(ld, dst, damn::amr::lease_of<std::decay_t<decltype(how)>>()); // first: dst wins
    leases.add(ld, src, damn::amr::Lease::read);
    body(copies.pairs, copies.access, ld);
}
} // namespace plamn::hierarchy


namespace plamn::hierarchy::detail
{
// level ln's copy: damn::mpi's over ranks, damn::amr's on one
template<std::size_t dim>
auto copy_on(damn::amr::cartesian::Hierarchy<dim>& h, std::size_t const ln, auto const how)
{
    return [&h, ln, how](auto const& pairs, auto const& access, auto& ld) {
        auto& n = h.levels[ln].links.neighbours;
        if (h.mpi())
            damn::mpi::copy(how, n, pairs, ld, access);
        else
            damn::amr::copy(how, n, pairs, ld, access);
    };
}
} // namespace plamn::hierarchy::detail


namespace plamn::hierarchy
{
template<std::size_t dim>
void copy(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t const ln,
          auto const how, std::string const& key)
{
    with_copy(models, ln, how, key, detail::copy_on(h, ln, how));
}

template<std::size_t dim, amr::ParticleRoute Copies>
void copy(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t const ln,
          auto const how, Copies const& copies)
{
    with_copy(models, ln, how, copies, detail::copy_on(h, ln, how));
}

template<std::size_t dim>
void refine(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t const ln,
            auto const& op, damn::amr::LevelRegion const region,
            std::vector<damn::amr::LevelPair> const& level_pairs, double const alpha)
{
    auto& l = h.levels[ln];
    detail::with_level_pair(models, ln, [&](auto& ld, auto& coarse) {
        auto const& pairs = detail::coarse_pairs(ld, coarse, level_pairs);
        damn::amr::Leases leases;
        detail::lease_level_pairs(leases, ld, coarse, pairs, /*refine=*/true);
        auto const by = [&](auto const& access) {
            if (h.mpi())
                damn::mpi::refine(op, region, *l.links.to_coarser, pairs, access, coarse, ld,
                                  alpha);
            else
                damn::amr::refine(op, region, *l.links.to_coarser, pairs, access, coarse, ld,
                                  alpha);
        };
        detail::with_level_access(h, ld, coarse, pairs, by);
    });
}

template<std::size_t dim, amr::ParticleRoute Refines>
void refine(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t const ln,
            auto const& op, damn::amr::LevelRegion const region, Refines const& refines)
{
    auto& l = h.levels[ln];
    detail::with_level_pair(models, ln, [&](auto& ld, auto& coarse) {
        damn::amr::Leases leases;
        detail::lease_level_pairs(leases, ld, coarse, refines.pairs, /*refine=*/true);
        auto const& access = detail::particle_access(ld, coarse, refines);
        if (h.mpi())
            damn::mpi::refine(op, region, *l.links.to_coarser, refines.pairs, access, coarse, ld);
        else
            damn::amr::refine(op, region, *l.links.to_coarser, refines.pairs, access, coarse, ld);
    });
}

template<std::size_t dim>
void coarsen(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t const ln,
             auto const& op, std::vector<damn::amr::LevelPair> const& pairs)
{
    auto& l = h.levels[ln];
    detail::with_level_pair(models, ln, [&](auto& ld, auto& coarse) {
        damn::amr::Leases leases;
        detail::lease_level_pairs(leases, ld, coarse, pairs, /*refine=*/false);
        auto const by = [&](auto const& access) {
            if (h.mpi())
                damn::mpi::coarsen(op, *l.links.to_coarser, pairs, access, ld, coarse);
            else
                damn::amr::coarsen(op, *l.links.to_coarser, pairs, access, ld, coarse);
        };
        detail::with_level_access(h, ld, coarse, pairs, by);
    });
}

template<std::size_t dim>
double alpha(damn::amr::cartesian::Hierarchy<dim> const& h, std::size_t const ln, double const t)
{
    auto const& l = h.levels[ln];
    return l.coarse_dt > 0 ? (t - l.coarse_t) / l.coarse_dt : 1;
}

template<std::size_t dim>
int time_ratio(damn::amr::cartesian::Hierarchy<dim> const& h, std::size_t const ln)
{
    if (h.time_ratio > 0)
        return h.time_ratio;
    auto const power = ln < h.time_ratio_powers.size() ? h.time_ratio_powers[ln] : 2;
    return power == 1 ? h.boxes.ratio : h.boxes.ratio * h.boxes.ratio;
}

template<std::size_t dim>
std::vector<int> time_ratios(damn::amr::cartesian::Hierarchy<dim> const& h)
{
    std::vector<int> ratios{1};
    for (std::size_t ln = 1; ln < static_cast<std::size_t>(h.boxes.max_levels); ++ln)
        ratios.push_back(time_ratio(h, ln));
    return ratios;
}
} // namespace plamn::hierarchy


namespace plamn::hierarchy::detail
{
template<typename Model, typename LD, damn::amr::Region region, damn::amr::Arrival arrival>
    requires(region != damn::amr::Region::Leaving and !damn::amr::TiledFieldsPatch<patch_of_t<LD>>)
auto const& copy_access(Model& model, LD& ld, std::string const& key,
                        damn::amr::CopyOp<region, arrival>)
{
    using Patch_t = patch_of_t<LD>;
    auto it       = model.field_access.find(key);
    if (it == model.field_access.end())
    {
        if (damn::amr::size(ld) == 0) // no patch here: never called, one per pair all the same
        {
            static thread_local std::vector<damn::amr::FieldAccess<Patch_t::field_ghost_width>>
                none;
            none.resize(model.resources.at(key).size());
            return none;
        }
        it = model.field_access
                 .emplace(key, damn::amr::field_access<Patch_t::field_ghost_width>(
                                   *ld.data[0], model.resources.at(key)))
                 .first;
    }
    damn::amr::fill_grid_tables(ld); // a regrid's new patches too, before the copy's tasks
    return it->second;
}

auto const& copy_access(auto&, auto&, std::string const&, auto)
{
    return damn::amr::by_name;
}

void with_level_pair(auto& models, std::size_t const ln, auto&& fn)
{
    models.visit(ln, [&](auto& fine) {
        models.visit(ln - 1, [&](auto& coarse) {
            fn(fine.levels[static_cast<int>(ln)], coarse.levels[static_cast<int>(ln) - 1]);
        });
    });
}

auto const& coarse_pairs(auto const&, auto const&, std::vector<damn::amr::LevelPair> const& pairs)
{
    return pairs;
}

template<typename Fine, typename Coarse>
    requires(!solver::coupling::is_mhd_level_v<Fine> and solver::coupling::is_mhd_level_v<Coarse>)
std::vector<damn::amr::LevelPair> coarse_pairs(Fine const&, Coarse const&,
                                               std::vector<damn::amr::LevelPair> const& pairs)
{
    return solver::coupling::to_mhd_coarse(pairs);
}

template<typename FineLD, typename CoarseLD, typename Refines>
    requires(std::is_same_v<patch_of_t<FineLD>, typename Refines::Patch_t>
             and std::is_same_v<patch_of_t<CoarseLD>, typename Refines::Patch_t>)
auto const& particle_access(FineLD&, CoarseLD&, Refines const& refines)
{
    return refines.access;
}

auto const& particle_access(auto&, auto&, auto const&)
{
    return damn::amr::by_name;
}

template<std::size_t dim, typename FineLD, typename CoarseLD>
    requires any_tiled_v<FineLD, CoarseLD>
void with_level_access(damn::amr::cartesian::Hierarchy<dim>&, FineLD&, CoarseLD&,
                       std::vector<damn::amr::LevelPair> const&, auto&& fn)
{
    fn(damn::amr::by_name);
}

template<std::size_t dim, typename FineLD, typename CoarseLD>
    requires(!any_tiled_v<FineLD, CoarseLD>)
void with_level_access(damn::amr::cartesian::Hierarchy<dim>& h, FineLD& fine, CoarseLD& coarse,
                       std::vector<damn::amr::LevelPair> const& pairs, auto&& fn)
{
    if (auto const* access = level_access(h, fine, coarse, pairs))
        fn(*access);
    else
        fn(damn::amr::by_name);
}

template<typename FineLD, typename CoarseLD>
    requires any_tiled_v<FineLD, CoarseLD>
void lease_level_pairs(damn::amr::Leases& leases, FineLD& fine_ld, CoarseLD& coarse_ld,
                       std::vector<damn::amr::LevelPair> const& pairs, bool const refine)
{
    static thread_local std::vector<std::string> fine, coarser, all; // read by add only
    fine.clear(), coarser.clear();
    for (auto const& p : pairs)
    {
        fine.push_back(p.fine);
        coarser.push_back(p.coarse);
        if (!p.coarse_new.empty())
            coarser.push_back(p.coarse_new);
    }
    all.assign(fine.begin(), fine.end());
    all.insert(all.end(), coarser.begin(), coarser.end());
    if (refine)
        leases.add(fine_ld, fine, damn::amr::Lease::fill);
    else
        leases.add(coarse_ld, coarser, damn::amr::Lease::fill);
    leases.add(fine_ld, all, damn::amr::Lease::read);
    leases.add(coarse_ld, all, damn::amr::Lease::read);
}

template<typename FineLD, typename CoarseLD>
    requires(!any_tiled_v<FineLD, CoarseLD>)
void lease_level_pairs(damn::amr::Leases&, FineLD&, CoarseLD&,
                       std::vector<damn::amr::LevelPair> const&, bool)
{
}

template<std::size_t dim, typename FineLD, typename CoarseLD>
    requires(!any_tiled_v<FineLD, CoarseLD>)
auto const* level_access(damn::amr::cartesian::Hierarchy<dim>& h, FineLD& fine, CoarseLD& coarse,
                         std::vector<damn::amr::LevelPair> const& pairs)
{
    using F        = patch_of_t<FineLD>;
    using C        = patch_of_t<CoarseLD>;
    using Access_t = level_access_t<FineLD, CoarseLD>;
    using Cached_t = std::optional<Access_t>;
    using Key_t    = damn::amr::cartesian::Hierarchy<dim>::AccessKey;
    std::type_index const fine_t{typeid(F)}, coarse_t{typeid(C)};
    // looked up by reference: the pairs copied into a key once, when first resolved
    auto it = h.level_access.find(
        std::tuple<std::type_index, std::type_index, std::vector<damn::amr::LevelPair> const&>{
            fine_t, coarse_t, pairs});
    if (it == h.level_access.end())
    {
        if (damn::amr::size(fine) == 0 or damn::amr::size(coarse) == 0)
            return static_cast<Access_t const*>(nullptr);
        it = h.level_access
                 .emplace(Key_t{fine_t, coarse_t, pairs},
                          damn::amr::level_field_access<{.coarse = C::field_ghost_width,
                                                         .fine   = F::field_ghost_width}>(
                              *coarse.data[0], *fine.data[0], pairs))
                 .first;
    }
    auto const& cached = std::any_cast<Cached_t const&>(it->second);
    if (!cached)
        return static_cast<Access_t const*>(nullptr);
    damn::amr::fill_grid_tables(fine);
    damn::amr::fill_grid_tables(coarse);
    return &*cached;
}
} // namespace plamn::hierarchy::detail

#endif // PLAMN_HIERARCHY_TRANSFERS_HPP
