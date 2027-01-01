#ifndef PLAMN_HIERARCHY_TRANSFERS_HPP
#define PLAMN_HIERARCHY_TRANSFERS_HPP

// the transfers of the models' data (solver::Models, given) across a hierarchy: within a level
//  (copy) and between levels (refine, coarsen), each level's model's, through damn's
//  (damn/mpi/level_transfers.hpp)

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy

#include "plamn/amr/particle_access.hpp"

#include "plamn/solver/coupling_names.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/copy_dao.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/mpi/level_transfers.hpp"

#include <cstddef>
#include <format>
#include <string>
#include <type_traits>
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
} // namespace plamn::hierarchy


namespace plamn::hierarchy::detail
{
// a level data's patch type
template<typename LD>
using patch_of_t = std::decay_t<decltype(*std::declval<LD&>().data[0])>;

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
} // namespace plamn::hierarchy::detail


namespace plamn::hierarchy
{
void with_copy(auto& models, std::size_t const ln, auto const how, std::string const& key,
               auto&& body)
{
    models.visit(ln, [&](auto& model) {
        auto const& resources = model.resources.at(key);
        auto& ld              = model.levels[static_cast<int>(ln)];
        damn::mpi::with_copy_leases(ld, how, resources, [&] {
            body(resources, damn::mpi::copy_access(model.field_access, ld, key, resources, how),
                 ld);
        });
    });
}

template<amr::ParticleRoute Copies>
void with_copy(auto& models, std::size_t const ln, auto const how, Copies const& copies,
               auto&& body)
{
    auto& ld = [&]() -> auto& {
        if constexpr (std::remove_cvref_t<decltype(models)>::fk_on)
            return models.fk.levels[static_cast<int>(ln)];
        else
            return models.hybrid.levels[static_cast<int>(ln)];
    }();
    damn::mpi::with_copy_leases(ld, how, copies.pairs,
                                [&] { body(copies.pairs, copies.access, ld); });
}

template<std::size_t dim>
void copy(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t const ln,
          auto const how, std::string const& key)
{
    with_copy(models, ln, how, key, [&](auto const& pairs, auto const& access, auto& ld) {
        damn::mpi::copy_level(h, ln, how, pairs, access, ld);
    });
}

template<std::size_t dim, amr::ParticleRoute Copies>
void copy(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t const ln,
          auto const how, Copies const& copies)
{
    with_copy(models, ln, how, copies, [&](auto const& pairs, auto const& access, auto& ld) {
        damn::mpi::copy_level(h, ln, how, pairs, access, ld);
    });
}

template<std::size_t dim>
void refine(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t const ln,
            auto const& op, damn::amr::LevelRegion const region,
            std::vector<damn::amr::LevelPair> const& level_pairs, double const alpha)
{
    detail::with_level_pair(models, ln, [&](auto& ld, auto& coarse) {
        damn::mpi::refine_level(h, ln, op, region, detail::coarse_pairs(ld, coarse, level_pairs),
                                ld, coarse, alpha);
    });
}

template<std::size_t dim, amr::ParticleRoute Refines>
void refine(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t const ln,
            auto const& op, damn::amr::LevelRegion const region, Refines const& refines)
{
    detail::with_level_pair(models, ln, [&](auto& ld, auto& coarse) {
        damn::mpi::refine_level_by(h, ln, op, region, refines.pairs,
                                   detail::particle_access(ld, coarse, refines), ld, coarse);
    });
}

template<std::size_t dim>
void coarsen(damn::amr::cartesian::Hierarchy<dim>& h, auto& models, std::size_t const ln,
             auto const& op, std::vector<damn::amr::LevelPair> const& pairs)
{
    detail::with_level_pair(models, ln, [&](auto& ld, auto& coarse) {
        damn::mpi::coarsen_level(h, ln, op, pairs, ld, coarse);
    });
}
} // namespace plamn::hierarchy


namespace plamn::hierarchy::detail
{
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
} // namespace plamn::hierarchy::detail

#endif // PLAMN_HIERARCHY_TRANSFERS_HPP
