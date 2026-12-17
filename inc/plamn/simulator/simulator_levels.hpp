#ifndef PLAMN_SIMULATOR_SIMULATOR_LEVELS_HPP
#define PLAMN_SIMULATOR_SIMULATOR_LEVELS_HPP

// plamn::Simulator: making and initializing levels
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

#include "plamn/core/data/electrons/closures.hpp"
#include "plamn/core/models/electromag_initializer.hpp"
#include "plamn/core/numerics/moments/momentum_tensor.hpp"
#include "plamn/core/numerics/primitive_conservative/primitive_conservative_transformer.hpp"

#include "plamn/amr/coarsen.hpp"
#include "plamn/amr/leases.hpp"
#include "plamn/amr/level_pairs.hpp"
#include "plamn/amr/refine.hpp"
#include "plamn/amr/resources.hpp"
#include "plamn/amr/split/splitter.hpp"
#include "plamn/amr/tagging.hpp"
#include "plamn/amr/untiled.hpp"

#include "plamn/models/hybrid/resources.hpp"
#include "plamn/models/hybrid/sets.hpp"

#include "plamn/hierarchy/regrid.hpp"
#include "plamn/hierarchy/transfers.hpp"

#include "plamn/solver/hybrid/compute.hpp"
#include "plamn/solver/hybrid/electron/closures.hpp"
#include "plamn/solver/hybrid/initialize.hpp"
#include "plamn/solver/hybrid/level_steps.hpp"
#include "plamn/solver/hybrid/model.hpp"
#include "plamn/solver/hybrid/patches.hpp"
#include "plamn/solver/mhd/initialize.hpp"
#include "plamn/solver/mhd/level_steps.hpp"
#include "plamn/solver/mhd/model.hpp"
#include "plamn/solver/models.hpp"

#include "plamn/load_balancer/weights.hpp"
#include "plamn/restarts/restarts.hpp"

#include "plamn/simulator/coupling.hpp"
#include "plamn/simulator/coupling_spec.hpp"
#include "plamn/simulator/decoupling.hpp"
#include "plamn/simulator/simulator.hpp" // IWYU pragma: keep (the class)

#include "damn/amr/cartesian/patch_shape.hpp"
#include "damn/amr/copy.hpp"
#include "damn/amr/coupling.hpp"
#include "damn/amr/decompose.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/neighbours.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/logger.hpp"

#include "dict.hpp"
#include "mkn/kul/env.hpp"
#include "mkn/kul/std/array.hpp"
#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

namespace plamn
{
template<auto opts>
damn::amr::Decompose<Simulator<opts>::dimension>
Simulator<opts>::decompose_in_(std::string const& partition)
{
    auto weigh = [this](int const l, std::vector<Box_t> const& patches) {
        if constexpr (Models_t::hybrid_on)
            if (!models_.is_mhd(static_cast<std::size_t>(l)))
                return isInitialized_
                           ? load_balancer::particle_weights(lb_, hierarchy_, models_, l, patches)
                           : load_balancer::box_weights(
                                 hierarchy_, models_, dict_["simulation"], l, patches,
                                 [this](int const l, Box_t const& b) {
                                     return layout_of_<
                                         typename solver::HybridModel<opts>::Patch_t::Layout_t>(l,
                                                                                                b);
                                 });
        std::vector<double> cells; // MHD: the work is per cell
        for (auto const& p : patches)
            cells.push_back(static_cast<double>(p.size()));
        return cells;
    };
    // the level 0 cells about level 1 its coarse step reads: where its level ghost particles
    //  split from (a particle ghost width, in coarse cells at most); running level 0's far part
    //  out of order would need the stages' ghost exchanges on top
    int near_band = lb_.spec.near_band;
    if constexpr (Models_t::hybrid_on)
        if (near_band < 0)
            near_band = static_cast<int>(solver::HybridModel<opts>::Patch_t::particle_ghost_width);
    damn::amr::Decompose<dimension> in{.topology  = hierarchy_.topology,
                                       .weigh     = weigh,
                                       .shape     = shape_(),
                                       .partition = partition,
                                       .spill     = lb_.spec.spill,
                                       .block     = lb_.block,
                                       .near_band = std::max(near_band, 0),
                                       .coupling  = coupling_()};
    return in;
}

// level ln from its boxes (that level's cells): planned_[ln] if decomposed with the others
// (initialization, rebalance: finest / aligned), else damn::amr::decompose_level
// (lb_.spec.partition, lb_.spec.spill; finest / aligned, a level alone: to the owners of the
// coarser cells under it), weighed by the particles each patch will hold (MHD levels: cells);
// refined levels' patches in whole coarse cells, so their tiles are even, starting on even indices
// (tile_set_mapper.hpp)
template<auto opts>
damn::amr::Coupling Simulator<opts>::coupling_() const
{
    int reach = 0; // the model's field ghost width
    if constexpr (Models_t::hybrid_on)
        reach = solver::HybridModel<opts>::Patch_t::field_ghost_width;
    else
        reach = solver::MHDModel<opts>::Patch_t::field_ghost_width;
    return coupling_of(decoupling_, reach + 1);
}

template<auto opts>
auto Simulator<opts>::shape_() const -> damn::amr::cartesian::PatchShape<dimension>
{
    auto const size = [](std::array<int, dimension> const& cells) {
        std::array<std::size_t, dimension> out{};
        for (std::size_t d = 0; d < dimension; ++d)
            out[d] = static_cast<std::size_t>(cells[d]);
        return out;
    };
    damn::amr::cartesian::PatchShape<dimension> shape{};
    shape.largest = size(patch_size_);
    for (auto const& cells : level_size_)
        shape.per_level.push_back(size(cells));
    if (smallest_patch_)
        shape.smallest = size(*smallest_patch_);
    return shape;
}

template<auto opts>
damn::amr::Level<Simulator<opts>::dimension>
Simulator<opts>::level_of_(int const ln, std::vector<Box_t> const& boxes)
{
    auto const l = static_cast<std::size_t>(ln);
    if (l < planned_.size())
    {
        std::size_t planned = 0, given = 0;
        for (auto const& p : planned_[l].patches)
            planned += p.box.size();
        for (auto const& b : boxes)
            given += b.size();
        if (planned != given)
            throw std::runtime_error("plamn Simulator: level " + std::to_string(ln)
                                     + " planned on other boxes");
        return planned_[l];
    }
    return damn::amr::decompose_level(hierarchy_.boxes, ln, boxes,
                                      decompose_in_(lb_.spec.partition));
}

template<auto opts>
void Simulator<opts>::make_level_(int const ln, std::vector<Box_t> const& boxes)
{
    DAMN_LOG_SCOPE(1, "Simulator::make_level_");
    damn::amr::set_level(hierarchy_.boxes, level_of_(ln, boxes));
    allocate_level_(ln);
}

template<auto opts>
void Simulator<opts>::allocate_level_(int const ln)
{
    resize_levels_(static_cast<std::size_t>(ln) + 1);
    models_.visit(static_cast<std::size_t>(ln), [&](auto& model) {
        // one allocation per set for the level: its local patches laid out, each bound by its
        //  place (allocate makes them in the same order)
        auto const& level = hierarchy_.boxes.levels[ln];
        using Patch_t     = std::remove_cvref_t<decltype(model)>::Patch_t;
        using Binding     = Patch_t::Binding;
        using Layout_t    = Patch_t::Layout_t;
        std::vector<Layout_t> layouts;
        for (auto const& p : damn::amr::local_patches(level, hierarchy_.rank))
            layouts.push_back(layout_of_<Layout_t>(ln, p.box));
        auto const sets   = make_sets_(model, ln, layouts);
        std::size_t index = 0;
        model.levels[ln]  = damn::amr::allocate(level, hierarchy_.rank, [&](auto const& p) {
            // no local patch: allocate's prototype (Patch{}), with sets of its own
            return make_patch_(model, ln, p.box,
                               layouts.empty() ? Binding{} : Binding{sets, index++});
        });
    });
    link_level_(ln);
}

template<auto opts>
template<typename Layout_t>
Layout_t Simulator<opts>::layout_of_(int const ln, Box_t const& box) const
{
    return Layout_t{box,
                    damn::amr::mesh_size(hierarchy_.boxes, ln),
                    damn::amr::position(hierarchy_.boxes, ln, box.lower),
                    ln,
                    &tiling_,
                    &clusters_};
}

template<auto opts>
auto Simulator<opts>::make_patch_(auto const& model, int const ln, Box_t const& box,
                                  auto&&... binding) const
{
    using Model_t = std::remove_cvref_t<decltype(model)>;
    if constexpr (solver::is_mhd_model_v<Model_t>)
    {
        using Patch_t     = Model_t::Patch_t;
        using Layout_t    = Patch_t::Layout_t;
        auto const layout = layout_of_<Layout_t>(ln, box);
        // without a binding: sets of its own, the external field's too
        if constexpr (sizeof...(binding) == 0)
            return std::make_unique<Patch_t>(
                layout, model.n_states(), under_hybrid_(ln),
                typename Patch_t::Binding{make_sets_(model, ln, std::vector{layout}), 0});
        else
            return std::make_unique<Patch_t>(layout, model.n_states(), under_hybrid_(ln),
                                             std::forward<decltype(binding)>(binding)...);
    }
    else
        return solver::hybrid::make_patch(
            model, layout_of_<typename Model_t::Patch_t::Layout_t>(ln, box), dict_["simulation"],
            solver::hybrid::surroundings(model, hierarchy_.boxes, ln, box),
            std::forward<decltype(binding)>(binding)...);
}

template<auto opts>
auto Simulator<opts>::make_sets_(auto const& model, int const ln, auto const& layouts) const
{
    using Patch_t = std::remove_cvref_t<decltype(model)>::Patch_t;
    if constexpr (solver::is_mhd_model_v<std::remove_cvref_t<decltype(model)>>)
        return Patch_t::make_sets(
            model.n_states(), layouts, under_hybrid_(ln),
            {external_field_.has_value(), external_field_ and external_field_->depends_on_time()});
    else
        return Patch_t::make_sets(dict_["simulation"], layouts, over_mhd_(ln),
                                  over_mhd_(ln) and simulator::coupling::syncs(coupling_spec_),
                                  over_mhd_(ln) and simulator::coupling::refluxes(coupling_spec_));
}

template<auto opts>
auto Simulator<opts>::regrid_make_(auto const& model, int const ln, auto const& map) const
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
            layouts.push_back(layout_of_<Layout>(ln, map.new_local[d].box));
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
            apart = make_sets_(model, ln, layouts);
            for (std::size_t i = 0; i < layouts.size(); ++i)
                slots.push_back(i);
        }
    }
    auto const into = apart ? apart : sets;
    return hierarchy::RegridMake{[this, &model, ln, &map, place = std::move(place),
                                  slots = std::move(slots), into](auto const& p) {
                                     for (std::size_t d = 0; d < map.new_local.size(); ++d)
                                         if (place[d] != none and map.new_local[d].box == p.box)
                                             return make_patch_(model, ln, p.box,
                                                                Binding{into, slots[place[d]]});
                                     return make_patch_(model, ln, p.box, Binding{});
                                 },
                                 sets};
}


// a hybrid level over an MHD level (fixed by the index: max_mhd_level)
template<auto opts>
bool Simulator<opts>::over_mhd_(int const ln) const
{
    if constexpr (Models_t::hybrid_on and Models_t::mhd_on)
    {
        if (ln == 0)
            return false;
        auto const l = static_cast<std::size_t>(ln);
        return models_.is_mhd(l - 1) and !models_.is_mhd(l);
    }
    else
        return false;
}

// the finest MHD level, a hybrid level over it (fixed by the index: max_mhd_level)
template<auto opts>
bool Simulator<opts>::under_hybrid_(int const ln) const
{
    if constexpr (Models_t::hybrid_on and Models_t::mhd_on)
    {
        if (ln + 1 >= hierarchy_.boxes.max_levels)
            return false;
        auto const l = static_cast<std::size_t>(ln);
        return models_.is_mhd(l) and !models_.is_mhd(l + 1);
    }
    else
        return false;
}

template<auto opts>
void Simulator<opts>::link_level_(int const ln)
{
    if constexpr (Models_t::mhd_on)
        if (models_.is_mhd(static_cast<std::size_t>(ln)))
            return link_mhd_level_(ln);
    if constexpr (Models_t::hybrid_on)
        link_hybrid_level_(ln);
}

// the level's neighbours, as far as its fields reach outside a patch: ghosts plus primal nodes;
//  to the coarser level, as far as a refined ghost's stencil reaches
template<auto opts>
void Simulator<opts>::link_mhd_level_(int const ln)
{
    auto constexpr gw = solver::MHDModel<opts>::Patch_t::field_ghost_width;
    hierarchy::link(hierarchy_, models_, ln, gw + 1, gw + 1 + 4, gw);
}

template<auto opts>
void Simulator<opts>::link_hybrid_level_(int const ln)
{
    using Patch_t     = solver::HybridModel<opts>::Patch_t;
    using Splitter_t  = solver::HybridModel<opts>::Splitter_t;
    auto const pgw    = Patch_t::particle_ghost_width;
    auto constexpr gw = Patch_t::field_ghost_width;
    // the level's neighbours, as far as any resource reaches outside its patch: field ghosts
    // plus primal nodes, or particle ghosts; to the coarser level: as far as a refined field
    // ghost's stencil, or a split particle's parent, reaches
    auto constexpr reach = std::max<int>(gw + 1, pgw);
    hierarchy::link(hierarchy_, models_, ln, reach,
                    reach + 2 * amr::splitBoxGrowth<Splitter_t>() + 4, gw);
}

template<auto opts>
void Simulator<opts>::initialize()
{
    DAMN_LOG_SCOPE(1, "Simulator::initialize");
    if (isInitialized_)
        throw std::runtime_error("plamn Simulator already initialized");
    auto const init = [&] {
        if constexpr (Models_t::mhd_on)
            if (models_.mhd_levels > 0)
                return initialize_mhd_();
        if constexpr (Models_t::hybrid_on)
            initialize_hybrid_();
    };
    init();
    for (std::size_t ln = 0; ln < hierarchy_.levels.size(); ++ln) // made, or loaded from a restart
        set_external_field_(ln, stepper_.time().t);
    isInitialized_ = true; // the levels' work done (a failure above is retried), then its record
    record_decomposition_("init", stepper_.time().t, /*always=*/true);
}

template<auto opts>
void Simulator<opts>::set_external_field_(std::size_t const ln, double const t)
{
    if (!external_field_)
        return;
    models_.visit(ln, [&](auto& model) {
        auto& ld = model.levels[static_cast<int>(ln)];
        for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
        {
            auto& patch = *ld.data[i];
            if constexpr (solver::is_mhd_model_v<std::remove_cvref_t<decltype(model)>>)
            {
                using V = typename std::decay_t<decltype(patch)>::Types::VecField_t;
                (*external_field_)(static_cast<V&>(*patch.external_B),
                                   patch.external_dBdt ? static_cast<V*>(&*patch.external_dBdt)
                                                       : nullptr,
                                   patch.layout, t);
            }
            else
                (*external_field_)(*patch.external_B,
                                   patch.external_dBdt ? &*patch.external_dBdt : nullptr,
                                   patch.layout, t);
        }
    });
}

// level 0 from the user's functions (MHD alone, one level: MHD refinement and coupling to hybrid
//  levels not yet)
template<auto opts>
void Simulator<opts>::initialize_mhd_()
{
    if (!restarts_.load_path.empty()) // pyphare's restart_time: the levels from the file
        load_restart_();
    else
    {
        make_level_(0, {hierarchy_.boxes.domain});
        auto level = mhd_level_(0);
        level.per_patch([&](auto& patch) {
            solver::mhd::initialize_state(models_.mhd, patch, dict_["simulation"]);
        });
        level.fill_state_ghosts(0, stepper_.time().start);
        // a face on a periodic boundary is initialized twice (at 0 and at L): every patch
        //  holding it takes the max of its copies, once, after the ghost fill
        level.copy(damn::amr::max_borders, "MHD_B");
        // the refinement boxes' levels, refined
        for (std::size_t ln = 1; ln <= refinement_boxes_.size(); ++ln)
        {
            make_level_(static_cast<int>(ln), refinement_boxes_[ln - 1]);
            initialize_refined_(ln, stepper_.time().start);
        }
        // tagging: each new level from the tags of the one under it, as long as some are (or
        //  from the supplied tag boxes); pretag is a hybrid one (B before any particle): the
        //  MHD state is already there to tag on
        if (tagging_)
            for (int ln = 0; ln + 1 < hierarchy_.boxes.max_levels; ++ln)
            {
                bool const supplied = !supplied_tag_boxes_.empty();
                if (supplied and static_cast<std::size_t>(ln) >= supplied_tag_boxes_.size())
                    break;
                auto const boxes = supplied ? supplied_tag_boxes_[ln] : cluster_(ln);
                if (boxes.empty())
                    break;
                clustered_.resize(static_cast<std::size_t>(ln) + 2);
                clustered_[ln + 1] = boxes;
                make_level_(ln + 1, boxes);
                initialize_refined_(static_cast<std::size_t>(ln) + 1, stepper_.time().start);
            }
        // every level's old state at t0, for the finer levels' time interpolation
        for (std::size_t ln = 0; ln < hierarchy_.levels.size(); ++ln)
            prepare_step_(static_cast<int>(ln), stepper_.time().start);
    }
    start_stepping_();
    isInitialized_ = true;
}

template<auto opts>
void Simulator<opts>::initialize_refined_mhd_(std::size_t const ln, double const t)
{
    using damn::amr::LevelRegion;
    std::vector<damn::amr::LevelPair> pairs{{"rho", "rho", ""}, {"Etot", "Etot", ""}};
    for (auto const& p : amr::vector_pairs("rhoV", "rhoV"))
        pairs.push_back(p);
    hierarchy::refine(hierarchy_, models_, ln, amr::FieldRefiner{}, LevelRegion::Interior, pairs);
    hierarchy::refine(hierarchy_, models_, ln, amr::FieldRefiner{}, LevelRegion::Interior,
                      amr::vector_pairs("B", "B"));
    auto& ld      = models_.mhd.levels[static_cast<int>(ln)];
    auto const dx = damn::amr::mesh_size(hierarchy_.boxes, static_cast<int>(ln));
    using Patch_t = solver::MHDModel<opts>::Patch_t;
    for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
    {
        amr::with_untiled_resources<Patch_t::field_ghost_width>(
            ld.data[i]->states[0].B.grids, [&](auto const& B) { // tiled: untiled copies
                amr::divergence_free_touch_up(B, ld.patches[i].box, ld.patches[i].box, dx);
            });
    }
    mhd_level_(ln).fill_state_ghosts(0, t);
}

template<auto opts>
void Simulator<opts>::initialize_refined_(std::size_t const ln, double const t)
{
    if (models_.is_mhd(ln))
        return initialize_refined_mhd_(ln, t);
    if constexpr (Models_t::hybrid_on)
    {
        init_fields_(ln, InitFrom::coarser, t);
        init_particles_(ln, InitFrom::coarser);
        init_moments_(ln, t);
    }
}

namespace detail
{
    // a coupling input or output of a hybrid patch by AMR index over cells: a tiled patch's
    //  leased untiled temporary, else its storage
    template<std::uint32_t gw>
    auto coupling_field(amr::TiledFieldsPatch auto& patch, std::string const& name,
                        auto const& cells)
    {
        auto* const f = patch.untiled.find(name);
        if (!f)
            throw std::logic_error("plamn coupling: " + name + " not leased");
        using F = std::remove_pointer_t<decltype(f)>;
        return simulator::coupling::At{amr::FieldResource<F, gw>{f}, cells};
    }
    template<std::uint32_t gw>
    auto coupling_field(auto& patch, std::string const& name, auto const& cells)
        requires(!amr::TiledFieldsPatch<decltype(patch)>)
    {
        using S = std::decay_t<decltype(patch)>::Storage_t;
        S* f    = nullptr;
        models::for_each_field_grid(patch, [&](std::string const& n, auto& grid) {
            if constexpr (std::is_same_v<std::decay_t<decltype(grid)>, S>)
                if (n == name)
                    f = std::addressof(grid);
        });
        if (!f)
            throw std::logic_error("plamn coupling: no field " + name);
        return simulator::coupling::At{amr::FieldResource<S, gw>{f}, cells};
    }
    // a computed scratch grid (not a named resource): leased here if tiled
    template<std::uint32_t gw>
    auto coupling_scratch(amr::TiledFieldsPatch auto& patch, std::string const& name, auto& grid,
                          auto const& cells)
    {
        auto& f = patch.untiled.lease(name, grid, patch.layout, amr::Lease::read);
        using F = std::decay_t<decltype(f)>;
        return simulator::coupling::At{amr::FieldResource<F, gw>{std::addressof(f)}, cells};
    }
    template<std::uint32_t gw>
    auto coupling_scratch(auto& patch, std::string const&, auto& grid, auto const& cells)
        requires(!amr::TiledFieldsPatch<decltype(patch)>)
    {
        return simulator::coupling::At{amr::field_resource<gw>(grid), cells};
    }
} // namespace detail

template<auto opts>
void Simulator<opts>::with_hybrid_fields_(std::size_t const ln,
                                          std::vector<std::string> const& outputs, auto&& fn)
{
    if constexpr (Models_t::hybrid_on)
    {
        using Patch_t         = solver::HybridModel<opts>::Patch_t;
        auto constexpr gw     = Patch_t::field_ghost_width;
        auto& model           = models_.hybrid;
        auto& ld              = model.levels[static_cast<int>(ln)];
        std::string const key = "/ions/momentum_tensor";
        if (damn::amr::size(ld) == 0)
            return;
        if (ld.data[0]->ions.size() != 1)
            throw std::runtime_error("plamn coupling: one ion population for now");
        auto const pop = ld.data[0]->ions.begin()->name();
        std::vector<std::string> inputs{pop + "_density", "ions_charge_density"};
        for (auto const c : {"x", "y", "z"})
        {
            inputs.push_back(pop + "_flux_" + c);
            inputs.push_back(std::string{"EM_B_"} + c);
            inputs.push_back(std::string{"EMAvg_E_"} + c);
        }
        amr::Leases leases;
        leases.add(ld, inputs, amr::Lease::read);
        leases.add(ld, outputs, amr::Lease::fill);
        auto const& tensor_names = solver::hybrid::computed_of(model, key).grids;
        for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
        {
            auto& patch       = *ld.data[i];
            auto const& cells = ld.patches[i].box;
            auto const field  = [&](std::string const& name) {
                return detail::coupling_field<gw>(patch, name, cells);
            };
            auto const grids   = solver::hybrid::computed_grids(model, patch, key);
            auto const scratch = [&](std::size_t k) {
                return detail::coupling_scratch<gw>(patch, tensor_names[k].first, *grids[k], cells);
            };
            auto const xyz = [&](std::string const& prefix) {
                return std::array{field(prefix + "x"), field(prefix + "y"), field(prefix + "z")};
            };
            simulator::coupling::HybridFields fields{
                .mass = patch.ions.begin()->mass(),
                .n    = field(pop + "_density"),
                .flux = xyz(pop + "_flux_"),
                .B    = xyz("EM_B_"),
                .E    = xyz("EMAvg_E_"), // the substep's mean: Faraday's
                .n_e  = field("ions_charge_density"),
                .M    = std::array{scratch(0), scratch(1), scratch(2), scratch(3), scratch(4),
                                   scratch(5)}};
            std::vector<decltype(field(""))> outs;
            for (auto const& name : outputs)
                outs.push_back(field(name));
            fn(fields, outs, cells);
        }
    }
}

template<auto opts>
void Simulator<opts>::sync_to_mhd_(std::size_t const ln, double const t)
{
    if constexpr (Models_t::hybrid_on and Models_t::mhd_on)
    {
        coupling_tensor_(ln, t);
        double const Te    = core::hybrid::coupling_Te(*models_.hybrid.electron_closure);
        double const gamma = models_.mhd.gamma;
        static std::vector<std::string> const names(models::hybrid::mhd_sync_names.begin(),
                                                    models::hybrid::mhd_sync_names.end());
        with_hybrid_fields_(ln, names, [&](auto const& fields, auto const& out, auto const& cells) {
            simulator::coupling::sync_state(fields, out, cells, coupling_spec_, Te, gamma);
        });
        hierarchy::coarsen(hierarchy_, models_, ln, amr::ElectricFieldCoarsener{},
                           simulator::coupling::sync_pairs());
        mhd_level_(ln - 1).fill_state_ghosts(0, t);
    }
}

template<auto opts>
void Simulator<opts>::coupling_tensor_(std::size_t const ln, double const t)
{
    if constexpr (Models_t::hybrid_on)
    {
        // after the level's last substep its new ghosts are its old ones (last_step)
        double const alpha = hierarchy_.levels[ln].ghosts_swapped
                                 ? 0.
                                 : std::clamp(hierarchy::alpha(hierarchy_, ln, t), 0., 1.);
        auto const deposit = [alpha](auto& patch, auto const& grids) {
            auto& tensor = patch.ions.momentumTensor();
            for (std::size_t c = 0; c < grids.size(); ++c)
            {
                tensor[c].setBuffer(grids[c]);
                grids[c]->fill(0.);
            }
            core::deposit_momentum_tensor<opts.interp_order>(tensor, patch.ions, patch.layout,
                                                             alpha);
        };
        solver::hybrid::compute_with(models_.hybrid, hybrid_level_(ln), "/ions/momentum_tensor",
                                     deposit);
    }
}

template<auto opts>
void Simulator<opts>::accumulate_reflux_(std::size_t const ln, double const t, double const coef)
{
    if constexpr (Models_t::hybrid_on and Models_t::mhd_on)
    {
        coupling_tensor_(ln, t);
        double const Te        = core::hybrid::coupling_Te(*models_.hybrid.electron_closure);
        double const gamma     = models_.mhd.gamma;
        auto const* const edge = coupling_spec_.area == simulator::coupling::Area::boundary
                                     ? &*coupling_edge_
                                     : nullptr;
        for (std::size_t d = 0; d < dimension; ++d)
        {
            auto const names = models::hybrid::mhd_reflux_names(d);
            with_hybrid_fields_(ln, {names.begin(), names.end()},
                                [&](auto const& fields, auto const& sums, auto const& cells) {
                                    simulator::coupling::accumulate_reflux(fields, sums, d, cells,
                                                                           coupling_spec_, Te,
                                                                           gamma, coef, edge);
                                });
        }
    }
}

template<auto opts>
void Simulator<opts>::reflux_to_mhd_(std::size_t const ln, double const t)
{
    if constexpr (Models_t::hybrid_on and Models_t::mhd_on)
    {
        static auto const electric = amr::vector_pairs("butcherE", "EM_fluxSum_E");
        auto const fluxes          = simulator::coupling::reflux_pairs(dimension, coupling_spec_);
        if (coupling_spec_.area == simulator::coupling::Area::boundary)
        {
            // off the border the MHD step's own fluxes and E, the coarsening's round trip
            //  giving them back: only the border's are the hybrid's
            simulator::coupling::ExceptOnEdge<amr::FieldRefiner, dimension> const keep_edge{
                {}, &*coupling_edge_};
            hierarchy::refine(hierarchy_, models_, ln, keep_edge, damn::amr::LevelRegion::Interior,
                              fluxes);
            hierarchy::refine(hierarchy_, models_, ln, keep_edge, damn::amr::LevelRegion::Interior,
                              electric);
        }
        hierarchy::coarsen(hierarchy_, models_, ln, amr::MHDFluxCoarsener{}, fluxes);
        hierarchy::coarsen(hierarchy_, models_, ln, amr::ElectricFieldCoarsener{}, electric);
        solver::mhd::redo_step(models_.mhd, mhd_level_(ln - 1), t);
    }
}

template<auto opts>
void Simulator<opts>::mhd_prims_over_(std::size_t const ln, bool const interior)
{
    if constexpr (Models_t::hybrid_on and Models_t::mhd_on)
    {
        using damn::amr::LevelRegion;
        mhd_level_(ln - 1).per_patch([&](auto& patch) {
            auto& u = patch.states[0];
            core::PrimitiveConservativeTransformer{models_.mhd.gamma}.to_primitive(
                patch.layout, u.rho, u.rhoV, u.B, u.Etot, u.V, u.P);
        });
        if (interior)
            hierarchy::refine(hierarchy_, models_, ln, amr::CellInjector{}, LevelRegion::Interior,
                              simulator::coupling::prim_pairs());
        hierarchy::refine(hierarchy_, models_, ln, amr::CellInjector{}, LevelRegion::LevelGhosts,
                          simulator::coupling::prim_pairs());
    }
}

template<auto opts>
void Simulator<opts>::spawn_level_ghosts_(std::size_t const ln, bool const new_ghosts,
                                          std::uint64_t const salt)
{
    if constexpr (Models_t::hybrid_on and Models_t::mhd_on)
    {
        using Patch_t     = solver::HybridModel<opts>::Patch_t;
        auto const pgw    = Patch_t::particle_ghost_width;
        auto const domain = damn::amr::level_domain(hierarchy_.boxes, static_cast<int>(ln));
        double const Te   = core::hybrid::coupling_Te(*models_.hybrid.electron_closure);
        auto& ld          = models_.hybrid.levels[static_cast<int>(ln)];
        for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
        {
            auto const& cell = ld.patches[i].box;
            static thread_local std::vector<Box_t> ghosts, rest; // used up per patch
            ghosts.assign(1, damn::core::grow(cell, mkn::kul::ConstArray<int, dimension>(pgw)));
            for (std::size_t d = 0; d < dimension; ++d)
                if (!hierarchy_.boxes.periodic[d])
                {
                    ghosts[0].lower[d] = std::max(ghosts[0].lower[d], domain.lower[d]);
                    ghosts[0].upper[d] = std::min(ghosts[0].upper[d], domain.upper[d]);
                }
            for (auto const& covered : damn::amr::covered_by_level(
                     hierarchy_.boxes, static_cast<int>(ln), ghosts.front()))
            {
                rest.clear();
                for (auto const& g : ghosts)
                    for (auto const& r : g.remove(covered))
                        rest.push_back(r);
                std::swap(ghosts, rest);
            }
            simulator::coupling::spawn(
                *ld.data[i], ghosts,
                [&](auto& pop) -> auto& {
                    return new_ghosts ? pop.levelGhostParticlesNew() : pop.levelGhostParticlesOld();
                },
                Te, salt);
        }
        solver::hybrid::own_level_ghosts(hybrid_level_(ln), new_ghosts);
    }
}

template<auto opts>
void Simulator<opts>::init_fields_(std::size_t const ln, InitFrom const from, double const t)
{
    if constexpr (Models_t::hybrid_on)
    {
        if (from == InitFrom::coarser and ln == 0)
            throw std::runtime_error("plamn Simulator: level 0 has no coarser level");
        if (fields_from_.size() <= ln)
            fields_from_.resize(ln + 1);
        fields_from_[ln] = from;
        auto level       = hybrid_level_(ln);
        if (from == InitFrom::functions)
            return solver::hybrid::fields_from_functions(models_.hybrid, level,
                                                         dict_["simulation"]);
        if (!models_.is_mhd(ln - 1))
            return solver::hybrid::refine_fields(models_.hybrid, level, t);
        if constexpr (Models_t::mhd_on)
        { // B from MHD's (coarse_pairs_), E from Ohm's law over the moments (init_moments_)
            // the ions' internal energy is (3/2) Pi: MHD's (gamma - 1)^-1 P agrees with it at 5/3
            if (std::abs(models_.mhd.gamma - 5. / 3.) > 1e-12)
                throw std::runtime_error("plamn coupling: MHD under hybrid levels needs gamma 5/3");
            mhd_prims_over_(ln, /*interior=*/true);
            solver::hybrid::refine_magnetic(models_.hybrid, level);
            level.fill_magnetic_ghosts("EM_B", t);
        }
    }
}

template<auto opts>
void Simulator<opts>::init_particles_(std::size_t const ln, InitFrom const from)
{
    if constexpr (Models_t::hybrid_on)
    {
        if (from == InitFrom::coarser and ln == 0)
            throw std::runtime_error("plamn Simulator: level 0 has no coarser level");
        auto level         = hybrid_level_(ln);
        bool const coarser = ln > 0;
        bool const mhd     = coarser and models_.is_mhd(ln - 1);
        // from empty: a failed attempt's particles dropped (none are the caller's before this
        //  phase: they are set after it)
        level.per_patch([](auto& patch) {
            for (auto& pop : patch.ions)
                for (auto* ps : {&pop.domainParticles(), &pop.levelGhostParticles(),
                                 &pop.levelGhostParticlesOld(), &pop.levelGhostParticlesNew()})
                    ps->clear();
        });
        if (from == InitFrom::functions)
            solver::hybrid::load_particles(models_.hybrid, level);
        else if (!mhd)
            solver::hybrid::refine_particles(models_.hybrid, level);
        if (!coarser)
            return;
        if (!mhd) // the level ghosts split from the coarser level's particles
            solver::hybrid::split_level_ghosts(models_.hybrid, level);
        if constexpr (Models_t::mhd_on)
            if (mhd)
            { // the domain (from the coarser level) and the level ghosts drawn from MHD's state
                double const Te = core::hybrid::coupling_Te(*models_.hybrid.electron_closure);
                auto& ld        = models_.hybrid.levels[static_cast<int>(ln)];
                if (from == InitFrom::coarser)
                    for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
                        simulator::coupling::spawn(
                            *ld.data[i], {ld.patches[i].box},
                            [](auto& pop) -> auto& { return pop.domainParticles(); }, Te,
                            simulator::coupling::Salt::domain);
                spawn_level_ghosts_(ln, /*new_ghosts=*/false,
                                    simulator::coupling::Salt::ghosts_at_init);
                level.per_patch([](auto& patch) {
                    for (auto& pop : patch.ions)
                        pop.levelGhostParticles() = pop.levelGhostParticlesOld();
                });
            }
        solver::hybrid::sort_refined_particles(models_.hybrid, level);
    }
}

// the moments, then the closure's state (the initial hierarchy's from the input; over an MHD
//  level none), then E from Ohm's law where the fields did not bring it (from the functions,
//  over an MHD level), else J
template<auto opts>
void Simulator<opts>::init_moments_(std::size_t const ln, double const t)
{
    if constexpr (Models_t::hybrid_on)
    {
        auto level         = hybrid_level_(ln);
        bool const mhd     = ln > 0 and models_.is_mhd(ln - 1);
        bool const from_fn = fields_from_.at(ln) == InitFrom::functions;
        solver::hybrid::level_moments<opts>(level);
        if (!mhd)
            solver::hybrid::seed_level(models_.hybrid, level, dict_["simulation"]);
        if (from_fn or mhd)
            solver::hybrid::ohm_fields(models_.hybrid, level, t);
        else
            solver::hybrid::ampere_fields(models_.hybrid, level);
    }
}

template<auto opts>
void Simulator<opts>::init_phase_(std::size_t const ln, std::uint8_t const phase)
{
    static constexpr std::array<char const*, 4> names{"made", "fields", "particles", "moments"};
    if (isInitialized_)
        throw std::runtime_error("plamn Simulator: initialized already");
    if (phase == 0)
    {
        if (ln != init_phases_.size())
            throw std::runtime_error("plamn Simulator: level " + std::to_string(ln)
                                     + " made after level " + std::to_string(init_phases_.size()));
        if (ln > 0 and init_phases_[ln - 1] < 4)
            throw std::runtime_error("plamn Simulator: level " + std::to_string(ln)
                                     + " made before level " + std::to_string(ln - 1)
                                     + " has its moments");
        return;
    }
    if (ln >= init_phases_.size() or init_phases_[ln] != phase)
        throw std::runtime_error(std::string{"plamn Simulator: level "} + std::to_string(ln) + " "
                                 + names[phase] + " out of order (its phases: made, fields, "
                                 + "particles, moments)");
}

template<auto opts>
void Simulator<opts>::reset_init()
{
    if (isInitialized_)
        throw std::runtime_error("plamn Simulator: initialized already");
    init_phases_.clear();
    fields_from_.clear();
    clustered_.clear();
    planned_.clear();
    if (!hierarchy_.levels.empty())
    {
        resize_levels_(0);
        hierarchy_.boxes.levels.clear();
    }
}

template<auto opts>
void Simulator<opts>::make_level(std::size_t const ln, std::vector<Box_t> const& boxes)
{
    init_phase_(ln, 0);
    make_level_(static_cast<int>(ln), boxes);
    init_phases_.push_back(1);
}

template<auto opts>
void Simulator<opts>::init_fields(std::size_t const ln, InitFrom const from)
{
    init_phase_(ln, 1);
    init_fields_(ln, from, stepper_.time().start);
    ++init_phases_[ln];
}

template<auto opts>
void Simulator<opts>::init_particles(std::size_t const ln, InitFrom const from)
{
    init_phase_(ln, 2);
    init_particles_(ln, from);
    ++init_phases_[ln];
}

template<auto opts>
void Simulator<opts>::init_moments(std::size_t const ln)
{
    init_phase_(ln, 3);
    init_moments_(ln, stepper_.time().start);
    ++init_phases_[ln];
}

template<auto opts>
void Simulator<opts>::initialize_hybrid_()
{
    if (!restarts_.load_path.empty()) // pyphare's restart_time: every level from the file
    {
        load_restart_();
        start_stepping_();
        isInitialized_ = true;
        return;
    }

    reset_init(); // from nothing

    std::optional<std::vector<std::vector<Box_t>>> pretag_boxes;
    if (tagging_ and !supplied_tag_boxes_.empty())
        pretag_boxes = supplied_tag_boxes_;
    else if (tagging_ and pretag_enabled_)
        pretag_boxes = pretag_();

    // every level known (pretag, tag_boxes; refinement boxes when decoupled) and a partition (or
    //  decoupling) that needs them all: decomposed together before any level is made, on the
    //  particles they will hold (none exist yet)
    auto known = refinement_boxes_.empty() ? pretag_boxes : std::nullopt;
    if (!refinement_boxes_.empty() and coupling_().on())
        known = refinement_boxes_;
    if (known
        and (lb_.spec.partition == "finest" or lb_.spec.partition == "aligned" or coupling_().on()))
    {
        std::vector<std::vector<Box_t>> boxes{{hierarchy_.boxes.domain}};
        for (auto const& b : *known)
        {
            if (b.empty() or static_cast<int>(boxes.size()) >= hierarchy_.boxes.max_levels)
                break;
            boxes.push_back(b);
        }
        planned_
            = damn::amr::decompose(hierarchy_.boxes, 0, boxes, decompose_in_(lb_.spec.partition));
    }

    // level 0 from the functions, every finer level from the one under it
    auto const init_level = [&](std::size_t const ln, std::vector<Box_t> const& boxes) {
        auto const from = ln == 0 ? InitFrom::functions : InitFrom::coarser;
        make_level(ln, boxes);
        init_fields(ln, from);
        init_particles(ln, from);
        init_moments(ln);
    };
    init_level(0, {hierarchy_.boxes.domain});
    for (std::size_t ln = 1; ln <= refinement_boxes_.size(); ++ln)
        init_level(ln, refinement_boxes_[ln - 1]);
    // tagging: each new level from the tags of the one under it, as long as some are (pretag:
    //  those boxes are known already)
    if (tagging_)
        for (int ln = 0; ln + 1 < hierarchy_.boxes.max_levels; ++ln)
        {
            if (pretag_boxes and static_cast<std::size_t>(ln) >= pretag_boxes->size())
                break;
            auto const boxes = pretag_boxes ? (*pretag_boxes)[ln] : cluster_(ln);
            if (boxes.empty())
                break;
            clustered_.resize(static_cast<std::size_t>(ln) + 2);
            clustered_[ln + 1] = boxes;
            init_level(static_cast<std::size_t>(ln) + 1, boxes);
        }
    finish_init_(); // initialized once the external field is set (initialize)
}

// the hierarchy made: the totals, every level's old fields, the steps from the start and the
//  first dt (adaptive: from the initialized levels); all recomputed from the levels, so repeated
//  after a failure the same
template<auto opts>
void Simulator<opts>::finish_init_()
{
    planned_.clear(); // made: later levels (regrids) level by level
    // the totals under a finer level the finer one's from the start, as after a synchronization
    //  (PLAMN_INIT_SYNC=0: each level's own deposit until the first synchronization, for
    //  etc/compare/phare with refinement boxes)
    static bool const init_sync = mkn::kul::env::get_as("PLAMN_INIT_SYNC", 1) != 0;
    if (init_sync)
        rebuild_moments_(0);
    // every level's E and B at t0, for the finer levels' time interpolation
    for (std::size_t ln = 0; ln < hierarchy_.levels.size(); ++ln)
        prepare_step_(static_cast<int>(ln), stepper_.time().start);

    start_stepping_();
}

template<auto opts>
void Simulator<opts>::finish_init()
{
    if (isInitialized_)
        throw std::runtime_error("plamn Simulator: initialized already");
    if (init_phases_.empty() or init_phases_.back() < 4)
        throw std::runtime_error("plamn Simulator: finish_init before every level has its moments");
    finish_init_();
    for (std::size_t ln = 0; ln < hierarchy_.levels.size(); ++ln)
        set_external_field_(ln, stepper_.time().t);
    isInitialized_ = true; // the levels' work done (a failure above is retried), then its record
    record_decomposition_("init", stepper_.time().t, /*always=*/true);
}

// refinement="tagging" with pretag: every level's boxes before any particle, from B alone as the
//  run computes it (level 0's from the functions, a finer level's refined from the coarser one,
//  with its ghosts), tagged and clustered as initialize does; the levels are dropped after, the
//  run then makes them with these boxes knowing all of them. Per level above 0, its boxes
template<auto opts>
std::vector<std::vector<typename Simulator<opts>::Box_t>> Simulator<opts>::pretag_()
{
    DAMN_LOG_SCOPE(1, "Simulator::pretag_");
    auto const& sim = dict_["simulation"];
    make_level_(0, {hierarchy_.boxes.domain});
    hybrid_level_(0).per_patch([&](auto& patch) {
        core::ElectromagInitializer<dimension>{sim["electromag"]}(patch.em, patch.layout);
    });
    hierarchy::copy(hierarchy_, models_, 0, damn::amr::fill_ghosts, "EM_B");

    std::vector<std::vector<Box_t>> boxes;
    for (int ln = 0; ln + 1 < hierarchy_.boxes.max_levels; ++ln)
    {
        auto level_boxes = cluster_(ln);
        if (level_boxes.empty())
            break;
        make_level_(ln + 1, level_boxes);
        solver::hybrid::refine_magnetic(models_.hybrid,
                                        hybrid_level_(static_cast<std::size_t>(ln) + 1));
        hybrid_level_(ln + 1).fill_magnetic_ghosts("EM_B", stepper_.time().start);
        boxes.push_back(std::move(level_boxes));
    }
    resize_levels_(0);
    hierarchy_.boxes.levels.clear();
    return boxes;
}

} // namespace plamn

#endif // PLAMN_SIMULATOR_SIMULATOR_LEVELS_HPP
