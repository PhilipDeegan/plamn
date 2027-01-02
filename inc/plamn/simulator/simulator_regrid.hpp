#ifndef PLAMN_SIMULATOR_SIMULATOR_REGRID_HPP
#define PLAMN_SIMULATOR_SIMULATOR_REGRID_HPP

// plamn::Simulator: tagging, clustering, regrid, load balancing
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

#include "plamn/amr/refine.hpp"
#include "plamn/amr/regrid_auto.hpp"
#include "plamn/amr/tagging.hpp"

#include "plamn/models/hybrid/resources.hpp"

#include "plamn/hierarchy/transfers.hpp"

#include "plamn/solver/hybrid/electron/closures.hpp"
#include "plamn/solver/hybrid/initialize.hpp"
#include "plamn/solver/hybrid/level_steps.hpp"
#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/hybrid/moments.hpp"
#include "plamn/solver/hybrid/patches.hpp"
#include "plamn/solver/hybrid/regrid.hpp"
#include "plamn/solver/levels.hpp"
#include "plamn/solver/mhd/regrid.hpp"
#include "plamn/solver/models.hpp"
#include "plamn/solver/work_timeline.hpp"

#include "plamn/load_balancer/weights.hpp"

#include "plamn/simulator/simulator.hpp" // IWYU pragma: keep (the class)

#include "damn/amr/clustering.hpp"
#include "damn/amr/copy_dao.hpp"
#include "damn/amr/decompose.hpp"
#include "damn/amr/field_resource.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/leases.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/regrid.hpp"
#include "damn/amr/untiled.hpp"
#include "damn/comm/reduce.hpp"
#include "damn/core/def.hpp"
#include "damn/core/exec/fan_out.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/logger.hpp"
#include "damn/mpi/clustering.hpp"
#include "damn/mpi/level_regrid.hpp"

#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"


namespace plamn
{
template<auto opts>
std::vector<damn::core::Point<int, Simulator<opts>::dimension>> Simulator<opts>::tags_(int const ln)
{
    DAMN_LOG_SCOPE(1, "Simulator::tags_");
    auto const dx = damn::amr::mesh_size(hierarchy_.boxes, ln);
    std::vector<damn::core::Point<int, dimension>> tagged;
    models_.visit(static_cast<std::size_t>(ln), [&](auto& model) {
        using Model_t   = std::remove_cvref_t<decltype(model)>;
        using Patch_t   = Model_t::Patch_t;
        using Resource  = damn::amr::FieldResource<damn::amr::resource_field_t<Patch_t>,
                                                   Patch_t::field_ghost_width>;
        bool const mhd  = solver::is_mhd_model_v<Model_t>;
        auto const& tag = mhd ? *mhd_tagging_ : *tagging_;
        auto& ld        = model.levels[ln];
        std::vector<std::string> tagged_on; // tiled fields: read on untiled temporaries
        for (auto const& q : tag.quantities)
            for (auto const& component : q.components)
                tagged_on.push_back(mhd ? component : "EM_" + component);
        damn::amr::Leases leases;
        leases.add(ld, tagged_on, damn::amr::Lease::read);
        // the patches as tasks, each into its own tags, joined in patch order: the same tags as
        //  one after the other
        std::vector<std::vector<damn::core::Point<int, dimension>>> of_patch(damn::amr::size(ld));
        damn::core::fan_out(of_patch.size(), [&](std::size_t const i) {
            auto& tagged        = of_patch[i];
            auto const resource = [&](std::string const& component) {
                auto const name = mhd ? component : "EM_" + component; // hybrid: EM_B_x...
                std::optional<Resource> r;
                damn::amr::with_resource(ld.data[i], name, [&](auto& x) {
                    if constexpr (std::is_same_v<std::decay_t<decltype(x)>, Resource>)
                        r = x;
                });
                if (!r)
                    throw std::runtime_error("plamn Simulator: no field " + name + " to tag on");
                return *r;
            };
            auto const& cells = ld.patches[i].box;
            // a criterion reading past the field ghosts leaves its excess untagged at the border
            auto const margin = std::visit(
                [](auto const& c) {
                    return std::max(std::decay_t<decltype(c)>::template reach<dimension>
                                        - static_cast<int>(Patch_t::field_ghost_width),
                                    0);
                },
                tag.criterion);
            auto const taggable = damn::core::shrink(cells, margin);
            if (tag.denoise > 0)
            { // the tags of a halo of ghost cells too, a tag's neighbours on other patches, where
              //  the ghosts reach the criterion's stencil around the halo; else the patch's own
                bool const halo = std::visit(
                    [](auto const& c) {
                        return Patch_t::field_ghost_width >= static_cast<std::uint32_t>(
                                   std::decay_t<decltype(c)>::template reach<dimension> + 1);
                    },
                    tag.criterion);
                auto around   = damn::core::grow(taggable, halo ? 1 : 0);
                auto const lv = damn::amr::level_domain(hierarchy_.boxes, ln);
                for (std::size_t d = 0; d < dimension; ++d)
                    if (!hierarchy_.boxes.periodic[d])
                    {
                        around.lower[d] = std::max(around.lower[d], lv.lower[d]);
                        around.upper[d] = std::min(around.upper[d], lv.upper[d]);
                    }
                for (auto const& c :
                     amr::denoised(amr::tagged_cells(tag, cells, around, dx, resource), taggable,
                                   around, tag.denoise))
                    tagged.push_back(c);
            }
            else
                for (auto const& c : amr::tagged_cells(tag, cells, taggable, dx, resource))
                    tagged.push_back(c);
        });
        for (auto const& patch : of_patch)
            tagged.insert(tagged.end(), patch.begin(), patch.end());
    });
    return tagged;
}

template<auto opts>
std::vector<typename Simulator<opts>::Box_t>
Simulator<opts>::cluster_(int const ln,
                          std::vector<damn::core::Point<int, dimension>> const& tagged)
{
    DAMN_LOG_SCOPE(1, "Simulator::cluster_");
    if (hierarchy_.n_ranks > 1)
        return damn::mpi::cluster(hierarchy_.boxes, ln, tagged, clustering_);
    return damn::amr::cluster(hierarchy_.boxes, ln,
                              damn::amr::tagged_tiles(hierarchy_.boxes, ln, tagged, clustering_),
                              clustering_);
}
} // namespace plamn


namespace plamn::detail
{
// whether every tag of a patch (its cells: cells), grown by reach, lies in the union of boxes
//  (and their periodic images: shifts) eroded by erode; a cell outside the level's domain
//  where it is not periodic counts as covered (nothing to refine there). Over the patch's
//  region only: memory as the rank's patches, not the level's domain
template<std::size_t dim>
bool covers(damn::core::Box<int, dim> const& cells,
            std::vector<damn::core::Point<int, dim>> const& tags,
            std::vector<damn::core::Box<int, dim>> const& boxes,
            std::vector<damn::core::Point<int, dim>> const& shifts,
            damn::core::Box<int, dim> const& domain, std::array<bool, dim> const& periodic,
            int const reach, int const erode)
{
    using Box_t       = damn::core::Box<int, dim>;
    auto const region = damn::core::grow(cells, reach + erode);
    auto const shape  = region.shape();
    auto const index  = [&](auto const& p) {
        std::size_t i = 0;
        for (std::size_t d = 0; d < dim; ++d)
            i = i * static_cast<std::size_t>(shape[d])
                + static_cast<std::size_t>(p[d] - region.lower[d]);
        return i;
    };
    std::vector<char> covered(region.size(), 0);
    for (auto const& b : boxes)
        for (auto const& s : shifts)
            if (auto const in = damn::core::shift(b, s) * region)
                damn::core::for_each_point(*in, [&](auto const& p) { covered[index(p)] = 1; });
    damn::core::for_each_point(region, [&](auto const& p) {
        for (std::size_t d = 0; d < dim; ++d)
            if (!periodic[d] and (p[d] < domain.lower[d] or p[d] > domain.upper[d]))
                covered[index(p)] = 1;
    });
    auto const kept = [&](auto const& p) { // covered, and so is every cell within erode
        bool all = true;
        damn::core::for_each_point(damn::core::grow(Box_t{p, p}, erode),
                                   [&](auto const& q) { all = all and covered[index(q)]; });
        return all;
    };
    for (auto const& t : tags)
    {
        if (!isIn(t, cells))
            continue;
        bool all = true;
        damn::core::for_each_point(damn::core::grow(Box_t{t, t}, reach),
                                   [&](auto const& p) { all = all and kept(p); });
        if (!all)
            return false;
    }
    return true;
}
} // namespace plamn::detail


namespace plamn
{
template<auto opts>
bool Simulator<opts>::finer_still_covers_(
    int const ln, std::vector<damn::core::Point<int, dimension>> const& tags,
    std::optional<std::vector<damn::core::Point<int, dimension>>>& fine_tags)
{
    DAMN_LOG_SCOPE(1, "Simulator::finer_still_covers_");
    auto const fine = static_cast<std::size_t>(ln) + 1;
    if (fine >= hierarchy_.levels.size() or fine >= clustered_.size())
        return false;

    // per local patch of a level: its tags (grown by the tag buffer) in boxes, eroded by erode
    auto const every_patch_covers = [&](int const l, auto const& tagged, auto const& boxes,
                                        int const erode) {
        auto shifts = damn::amr::periodic_shifts(hierarchy_.boxes, l);
        shifts.insert(shifts.begin(), damn::core::Point<int, dimension>{});
        auto const domain  = damn::amr::level_domain(hierarchy_.boxes, l);
        auto const patches = damn::amr::local_patches(hierarchy_.boxes.levels[l], hierarchy_.rank);
        std::vector<char> covered(patches.size(), 0); // the patches as tasks
        damn::core::fan_out(patches.size(), [&](std::size_t const k) {
            covered[k] = detail::covers(patches[k].box, tagged, boxes, shifts, domain,
                                        hierarchy_.boxes.periodic, clustering_.tag_buffer, erode);
        });
        return std::ranges::all_of(covered, [](char const c) { return c != 0; });
    };

    // level ln's tags inside level ln + 1 (coarsened)
    std::vector<Box_t> coarse;
    for (auto const& b : clustered_[fine])
        coarse.push_back(damn::core::coarsen(b, hierarchy_.boxes.ratio));
    bool covered = every_patch_covers(ln, tags, coarse, 0);

    // level ln + 1's tags clear of its edge by the nesting buffer: level ln + 2 can follow them
    if (covered and fine + 1 < static_cast<std::size_t>(hierarchy_.boxes.max_levels))
        covered = every_patch_covers(static_cast<int>(fine),
                                     fine_tags.emplace(tags_(static_cast<int>(fine))),
                                     clustered_[fine], clustering_.nesting_buffer);

    bool any_tag = !tags.empty(), all_covered = covered;
    if (hierarchy_.n_ranks > 1)
    {
        any_tag     = damn::comm::any(any_tag);
        all_covered = damn::comm::all(all_covered);
    }
    return any_tag and all_covered; // no tag anywhere: clustered (empty), the finer levels go
}

// after a regrid or a rebalance: every level's totals from the finest (or highest) down to
//  `lowest` (the coarsest whose finer level may have changed) from its own populations, then
//  coarsened from the finer level as a synchronization does, then their ghosts: under a finer level
//  the totals are the finer level's. The populations' moments are deposits of the particles, moved
//  or split (regrid_hybrid_data_)
template<auto opts>
void Simulator<opts>::rebuild_moments_(int const lowest, int const highest,
                                       std::optional<double> const t)
{
    if constexpr (Models_t::hybrid_on)
        for (auto ln = std::min(static_cast<int>(hierarchy_.levels.size()) - 1, highest);
             ln >= std::max(lowest, 0); --ln)
        {
            auto const l = static_cast<std::size_t>(ln);
            if (models_.is_mhd(l))
                continue;
            solver::hybrid::compute_moments<opts>(hybrid_level_(l));
            if (l + 1 < hierarchy_.levels.size() and !models_.is_mhd(l + 1))
            { // with the closure's part (polytropic: Pe), as a synchronization
                auto finer = hybrid_level_(l + 1);
                solver::hybrid::coarsen_moments(finer);
                solver::hybrid::synchronize_level(models_.hybrid, finer);
            }
            hierarchy::copy(hierarchy_, models_, ln, damn::amr::fill_ghosts, "IonMoments");
        }
    // then the refined levels' level ghosts from their coarser levels' totals, coarsest first: at
    //  t if the coarser level is ahead (a level regridded after one of its substeps), else its
    //  current ones
    if constexpr (Models_t::hybrid_on)
        for (auto ln = std::max(lowest, 1);
             ln <= std::min(static_cast<int>(hierarchy_.levels.size()) - 1, highest); ++ln)
        {
            auto const l = static_cast<std::size_t>(ln);
            if (models_.is_mhd(l))
                continue;
            auto level = hybrid_level_(l);
            if (t and level.alpha(*t) < 1)
                level.fill_moment_level_ghosts(*t);
            else
                level.fill_moment_level_ghosts();
        }
}

// level 0 partitioned again by the particles it holds: the domain's patches (as at setup) cut
// on blocks where a rank's share ends inside one (damn::amr::decompose_level, "levels"), so
// level 0's boxes may change; its data moved to the new owners, its ghosts and moments
// refilled; then each finer level the same (regrid_level_ onto its own boxes: nothing new to
// refine)
template<auto opts>
void Simulator<opts>::rebalance_(double const t)
{
    DAMN_LOG_SCOPE(1, "Simulator::rebalance_");

    // level 0 afresh ("levels": cut where a rank's share ends in a patch), by its particles
    auto const weigh = [this](int const ln, std::vector<Box_t> const& boxes) {
        return load_balancer::particle_weights(lb_, hierarchy_, models_, ln, boxes);
    };
    damn::amr::Decompose<dimension> in{.topology  = hierarchy_.topology,
                                       .weigh     = weigh,
                                       .shape     = shape_.patches,
                                       .partition = "levels",
                                       .block     = lb_.block,
                                       .coupling  = coupling_()};
    DAMN_SUPER_DEBUG_DO(auto const debug_before = load_balancer::state(
                            lb_, hierarchy_, models_, [this](auto const& name, auto const ln) {
                                return level_values(name, ln);
                            });)
    auto const old0 = hierarchy_.boxes.levels[0];
    // "finest" / "aligned", or decoupling: every level decomposed together (their boxes known:
    //  clustered_), on the particles they hold; the finer levels below take theirs through
    //  level_of_
    if (lb_.spec.partition == "finest" or lb_.spec.partition == "aligned" or coupling_().on())
    {
        std::vector<std::vector<Box_t>> boxes{{hierarchy_.boxes.domain}};
        for (std::size_t ln = 1; ln < hierarchy_.levels.size(); ++ln)
            boxes.push_back(clustered_[ln]);
        shape_.planned
            = damn::amr::decompose(hierarchy_.boxes, 0, boxes, decompose_in_(lb_.spec.partition));
    }
    auto level0 = shape_.planned.empty() ? damn::amr::decompose_level(hierarchy_.boxes, 0,
                                                                      {hierarchy_.boxes.domain}, in)
                                         : shape_.planned[0];

    if (!damn::amr::same_decomposition(old0, level0))
    {
        auto const finer = std::vector<damn::amr::Level<dimension>>(
            hierarchy_.boxes.levels.begin() + 1, hierarchy_.boxes.levels.end());
        damn::amr::set_level(hierarchy_.boxes, level0); // drops the finer: put back below
        for (auto const& level : finer)
            damn::amr::set_level(hierarchy_.boxes, level);

        auto const map
            = damn::amr::make_regrid_map(old0, hierarchy_.boxes.levels[0], hierarchy_.rank,
                                         damn::amr::periodic_shifts(hierarchy_.boxes, 0));
        auto& ld = data_(0);
        ld       = damn::mpi::regrid_level(map, std::move(ld),
                                           solver::regrid_make(maker_(), models_.hybrid, 0, map),
                                           /*mpi=*/true);
        for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
        {
            ld.data[i]->rebox(solver::hybrid::surroundings(models_.hybrid, hierarchy_.boxes, 0,
                                                           ld.patches[i].box));
            for (auto& pop : ld.data[i]->ions)
                pop.patchGhostParticles().clear();
        }
        solver::link(hierarchy_, models_, 0);
        set_external_field_(0, t);
        hybrid_level_(0).fill_magnetic_ghosts("EM_B", t);
        hybrid_level_(0).fill_electric_ghosts("EM_E", t);
        // the moments deposited again from the moved particles, the totals under level 1
        //  coarsened again after the finer levels (rebuild_moments_)
        solver::hybrid::refined_moments(models_.hybrid, hybrid_level_(0));
        hierarchy::copy(hierarchy_, models_, 0, damn::amr::fill_ghosts, "IonPopMoments");
        prepare_step_(0, t);
    }

    // every finer level, coarser to finer, each onto its own boxes, the finer kept: moved if its
    //  owners changed, else only linked to its coarser level again (which may have moved)
    for (std::size_t ln = 1; ln < hierarchy_.levels.size(); ++ln)
    {
        auto const l = static_cast<int>(ln);
        if (damn::amr::same_decomposition(hierarchy_.boxes.levels[ln],
                                          level_of_(l, clustered_[ln])))
            solver::link(hierarchy_, models_, l);
        else
            regrid_level_(l, clustered_[ln], t, /*keep_finer=*/true, /*moved=*/true);
    }
    shape_.planned.clear();
    rebuild_moments_(0);
    DAMN_SUPER_DEBUG_DO(
        damn::amr::check_kept(debug_before,
                              load_balancer::state(lb_, hierarchy_, models_,
                                                   [this](auto const& name, auto const ln) {
                                                       return level_values(name, ln);
                                                   }),
                              t);)
    record_decomposition_("rebalance", t);
}


template<auto opts>
std::optional<int> Simulator<opts>::auto_root_(int const ln)
{
    DAMN_LOG_SCOPE(1, "Simulator::auto_root_");
    auto const finest = static_cast<int>(hierarchy_.levels.size()) - 1;
    auto const last   = std::min(finest, hierarchy_.boxes.max_levels - 2);
    std::vector<amr::LevelProbe> probes;
    for (int j = ln; j <= last; ++j)
    {
        amr::ProbeRegions<dimension> regions{.domain = damn::amr::level_domain(hierarchy_.boxes, j),
                                             .nesting_buffer
                                             = j > 0 ? clustering_.nesting_buffer : 0};
        for (auto const& p : hierarchy_.boxes.levels[static_cast<std::size_t>(j)].patches)
            regions.level.push_back(p.box);
        if (j < finest)
        {
            auto& finer = regions.finer.emplace();
            for (auto const& p : hierarchy_.boxes.levels[static_cast<std::size_t>(j) + 1].patches)
                finer.push_back(damn::core::coarsen(p.box, hierarchy_.boxes.ratio));
            regions.shifts = damn::amr::periodic_shifts(hierarchy_.boxes, j);
            regions.shifts.insert(regions.shifts.begin(), damn::core::Point<int, dimension>{});
        }
        auto p = amr::probe(tags_(j), regions);
        if (hierarchy_.n_ranks > 1)
            p = {.tagged        = damn::comm::any(p.tagged),
                 .outside_finer = damn::comm::any(p.outside_finer),
                 .near_edge     = damn::comm::any(p.near_edge)};
        probes.push_back(p);
    }
    return amr::first_to_rebuild(probes, ln, finest);
}

// every level but the finest allowed tagged again: a finer level is regridded (made, if new;
// removed, with the finer, if nothing is tagged) when it no longer covers its coarser level's
// tags or its own come too close to its edge (finer_still_covers_), and then only if its
// clustered boxes changed
template<auto opts>
void Simulator<opts>::regrid_(double const t, int const from, bool const always)
{
    DAMN_LOG_SCOPE(1, "Simulator::regrid_");
    // coarser to finer: a level regridded keeps its finer levels (keep_finer), each regridded in
    //  turn onto its new boxes, its data moved from the old level where they overlap (SAMRAI's
    //  regrid: the old finer data is not refined again from the new coarser level)
    bool coarser_regridded = false;
    // level ln + 1's tags from level ln's edge rule: still its tags while it stays as it is
    std::optional<std::vector<damn::core::Point<int, dimension>>> next_tags;
    for (int ln = from;
         ln + 1 < hierarchy_.boxes.max_levels and ln < static_cast<int>(hierarchy_.levels.size());
         ++ln)
    {
        auto const tags = [&] {
            solver::TimelinePhase const in{&timeline_, std::size_t(ln), "op", "regrid_tags"};
            return next_tags ? *std::exchange(next_tags, std::nullopt) : tags_(ln);
        }();
        {
            solver::TimelinePhase const in{&timeline_, std::size_t(ln), "op", "regrid_covers"};
            if (!always and !coarser_regridded and finer_still_covers_(ln, tags, next_tags))
                continue;      // the edge rule: level ln + 1 still covers what level ln tags
            next_tags.reset(); // level ln + 1 regridded: its tags made again
        }
        auto const boxes = [&] {
            solver::TimelinePhase const in{&timeline_, std::size_t(ln), "op", "regrid_cluster"};
            return cluster_(ln, tags);
        }();
        auto const fine = static_cast<std::size_t>(ln) + 1;
        clustered_.resize(std::max(clustered_.size(), fine + 1));
        if (fine < hierarchy_.levels.size() and boxes == clustered_[fine] and !always
            and !coarser_regridded)
            continue;
        if (boxes.empty())
        {
            solver::resize_levels(hierarchy_, models_, fine);
            clustered_.resize(fine);
            damn::amr::remove_finer_levels(hierarchy_.boxes, ln);
            break;
        }
        clustered_[fine]  = boxes;
        coarser_regridded = true;
        if (fine < hierarchy_.levels.size())
        {
            solver::TimelinePhase const in{&timeline_, fine, "op", "regrid_level"};
            regrid_level_(ln + 1, boxes, t, /*keep_finer=*/true);
        }
        else
        {
            make_level_(ln + 1, boxes);
            initialize_refined_level_(ln + 1, stepper_.time().start);
            prepare_step_(ln + 1, t);
            set_external_field_(fine, t);
        }
    }
    {
        solver::TimelinePhase const in{&timeline_, 0, "op", "regrid_moments"};
        rebuild_moments_(from, std::numeric_limits<int>::max(), t);
    }
    record_decomposition_("regrid", t);
}

// level ln onto new boxes, at t (every level synchronized): its data moved where the old level
// was (damn::amr::regrid), refined from the coarser level elsewhere (moments: copied
// where the old level was, not deposited again); finer levels go, the caller makes them again,
// unless keep_finer (a rebalance or a tagging regrid: the caller regrids each finer level onto its
// new boxes after this one, coarser to finer, which also links them to their new coarser level)
template<auto opts>
void Simulator<opts>::regrid_level_(int const ln, std::vector<Box_t> const& boxes, double const t,
                                    bool const keep_finer, bool const moved)
{
    DAMN_LOG_SCOPE(1, "Simulator::regrid_level_");
    auto const fine = static_cast<std::size_t>(ln);

    // the old level's cells, periodic images included
    std::vector<Box_t> old_cells;
    {
        auto shifts = damn::amr::periodic_shifts(hierarchy_.boxes, ln);
        shifts.insert(shifts.begin(), damn::core::Point<int, dimension>{});
        for (auto const& p : hierarchy_.boxes.levels[ln].patches)
            for (auto const& shift : shifts)
                old_cells.push_back(damn::core::shift(p.box, shift));
    }
    auto const old_level = hierarchy_.boxes.levels[ln];
    auto const finer
        = keep_finer ? std::vector<damn::amr::Level<dimension>>(
                           hierarchy_.boxes.levels.begin() + ln + 1, hierarchy_.boxes.levels.end())
                     : std::vector<damn::amr::Level<dimension>>{};
    solver::resize_levels(hierarchy_, models_,
                          keep_finer ? std::max(hierarchy_.levels.size(), fine + 1) : fine + 1);
    damn::amr::set_level(hierarchy_.boxes, level_of_(ln, boxes)); // drops the finer: put back below
    for (auto const& level : finer)
        damn::amr::set_level(hierarchy_.boxes, level);
    bool const hybrid_moved = moved and !models_.is_mhd(fine);
    auto const map
        = damn::amr::make_regrid_map(old_level, hierarchy_.boxes.levels[ln], hierarchy_.rank,
                                     damn::amr::periodic_shifts(hierarchy_.boxes, ln),
                                     hybrid_moved ? moved_ghosts_(ln) : damn::amr::RegridGhosts{});

    if (models_.is_mhd(fine))
    {
        if constexpr (Models_t::mhd_on)
            regrid_mhd_data_(ln, map, old_cells, t);
    }
    else if constexpr (Models_t::hybrid_on)
        regrid_hybrid_data_(ln, map, old_cells, t, hybrid_moved);
    set_external_field_(fine, t); // its new cells: nothing refines it
}

template<auto opts>
damn::amr::RegridGhosts Simulator<opts>::moved_ghosts_(int const ln)
{
    damn::amr::RegridGhosts out;
    if constexpr (Models_t::hybrid_on)
    {
        using Patch_t = solver::HybridModel<opts>::Patch_t;
        out.reach     = std::max(static_cast<int>(Patch_t::field_ghost_width) + 1,
                                 static_cast<int>(Patch_t::particle_ghost_width));
        auto& ld      = data_(static_cast<std::size_t>(ln));
        if (damn::amr::size(ld) > 0)
            models::for_each_field_grid(*ld.data[0], [&](std::string_view const name, auto&) {
                out.fields.emplace_back(name);
            });
        for (auto const& name : models_.hybrid.population_names)
            out.items.push_back(name + "_level_ghost_old");
    }
    return out;
}

template<auto opts>
void Simulator<opts>::regrid_hybrid_data_(int const ln, auto const& map,
                                          std::vector<Box_t> const& old_cells, double const t,
                                          bool const moved)
{
    auto const fine = static_cast<std::size_t>(ln);
    auto const make = solver::regrid_make(maker_(), models_.hybrid, ln, map);
    auto& ld        = data_(fine);
    ld              = damn::mpi::regrid_level(map, std::move(ld), make, hierarchy_.mpi());
    for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
        ld.data[i]->rebox(
            solver::hybrid::surroundings(models_.hybrid, hierarchy_.boxes, ln, ld.patches[i].box));
    solver::link(hierarchy_, models_, ln);
    hierarchy_.levels[fine].coarse_t  = t;
    hierarchy_.levels[fine].coarse_dt = 0;     // the coarser level's data at t
    if (fine > 0 and models_.is_mhd(fine - 1)) // the primitives at t, no step behind them
    {
        mhd_prims_over_(fine, /*interior=*/false);
        keep_mhd_prims_old_(fine);
    }
    solver::hybrid::regridded(models_.hybrid, hybrid_level_(fine), old_cells, t, moved);
    prepare_step_(ln, t);
}

template<auto opts>
void Simulator<opts>::regrid_mhd_data_(int const ln, auto const& map,
                                       std::vector<Box_t> const& old_cells, double const t)
{
    auto const fine = static_cast<std::size_t>(ln);
    auto const make = solver::regrid_make(maker_(), models_.mhd, ln, map);
    auto& ld        = models_.mhd.levels[ln];
    ld              = damn::mpi::regrid_level(map, std::move(ld), make, hierarchy_.mpi());
    solver::link(hierarchy_, models_, ln);
    hierarchy_.levels[fine].coarse_t  = t;
    hierarchy_.levels[fine].coarse_dt = 0; // the coarser level's data at t
    solver::mhd::regridded(mhd_level_(fine), old_cells, t);
    prepare_step_(ln, t);
}

// a new level ln (regrid_), from the coarser level
template<auto opts>
void Simulator<opts>::initialize_refined_level_(int const ln, double const t)
{
    auto const fine = static_cast<std::size_t>(ln);
    if (models_.is_mhd(fine))
    {
        if constexpr (Models_t::mhd_on)
            initialize_refined_mhd_(fine, t);
    }
    else if constexpr (Models_t::hybrid_on)
    {
        auto level = hybrid_level_(fine);
        solver::hybrid::initialize_refined(models_.hybrid, level, t);
        // made by a regrid: the closure's state from the coarser level now
        solver::hybrid::refine_state_level(models_.hybrid, level, amr::FieldRefiner{}, t);
    }
}
} // namespace plamn

#endif // PLAMN_SIMULATOR_SIMULATOR_REGRID_HPP
