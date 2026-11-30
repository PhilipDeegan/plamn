#ifndef PLAMN_MODELS_HYBRID_PATCH_HPP
#define PLAMN_MODELS_HYBRID_PATCH_HPP

// one patch of a hybrid level, its views and the storage under them (its slices of the level's
// sets, LevelSets); the resources damn's schedules may move: doc/models/hybrid/patch.md
// not movable: the views, and the electrons' copies of the ions and J views, point at members

#include "mkn/kul/for.hpp"
#include "damn/core/geometry/box.hpp"
#include "mkn/kul/env.hpp"
#include "plamn/core/def.hpp"
#include "plamn/plamn_core.hpp"
#include "plamn/core/data/electrons/closures.hpp"
#include "plamn/core/data/tensorfield/tensorfield.hpp"
#include "plamn/core/utilities/variants.hpp"
#include "plamn/amr/untiled.hpp"
#include "plamn/core/data/ions/ion_population/particle_pack.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover.hpp"
#include "plamn/initializer/data_provider.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"
#include "plamn/models/hybrid/sets.hpp"
#include "plamn/models/level_sets.hpp"
#include "damn/core/memory/allocators.hpp"
#include "dict.hpp"
#include "mkn/kul/math.hpp"
#include "plamn/core/data/field/field_tiles.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <cstddef>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>
#include <format>
#include <ranges>

namespace plamn::models
{
template<typename Scalar>
struct SetSpec;

template<auto opts>
struct HybridPatch
{
    using Types       = core::PLAMN_Types<opts>::Hybrid;
    using Layout_t    = Types::Layout_t;
    using Grid_t      = Types::Grid_t;
    using Particles_t = Types::Particles_t;

    auto static constexpr dimension            = Layout_t::dimension;
    auto static constexpr field_ghost_width    = Layout_t::ghost_width;
    auto static constexpr particle_ghost_width = Layout_t::options.particle_ghost_width;

    using Electromag_t = Types::Electromag_t;
    using VecField_t   = Types::VecField_t;
    using Ions_t       = Types::Ions_t;
    using Electrons_t  = Types::Electrons_t;
    // AoSMapped: the serial per patch mover, else a level's (solver/hybrid/advance.hpp)
    using ParticlesSynchronisedMover_t
        = core::ParticlesSynchronisedMoverFor_t<Particles_t, Layout_t>;
    static constexpr bool per_patch_mover
        = std::is_same_v<ParticlesSynchronisedMover_t,
                         core::ParticlesSynchronisedMover<Particles_t, Layout_t>>;
    using Boxing_t = ParticlesSynchronisedMover_t::Boxing_t;
    using Box_t    = damn::core::Box<int, dimension>;

    template<std::size_t N>
    using Grids = std::array<Grid_t, N>;

    // a field's storage, over its slice of the level's sets: a view (untiled), a tile set over
    //  it (tiled: its tiles one after another in the slice)
    static constexpr bool tiled = core::is_tiled(opts.layout_mode);
    using Field_t               = Types::Field_t;
    using Storage_t             = std::conditional_t<tiled, Grid_t, Field_t>;
    template<std::size_t N>
    using Stores = std::array<Storage_t, N>;
    using Qty    = core::HybridQuantity::Scalar;

    // the level's sets this patch is laid out in, and its place there (LevelSets)
    using Sets_t = LevelSets<opts.alloc_mode, Qty>;
    struct Binding
    {
        std::shared_ptr<Sets_t> sets;
        std::size_t index = 0;
    };

    // the sets of this model's patches (models/hybrid/sets.hpp): dict the "simulation" node
    static std::vector<SetSpec<Qty>> set_specs(initializer::Dict const& dict)
    {
        std::vector<std::string> populations;
        auto const& ions = dict["ions"];
        auto const n     = ions["nbrPopulations"].template to<std::size_t>();
        for (std::size_t i = 0; i < n; ++i)
            populations.push_back(
                ions["pop" + std::to_string(i)]["name"].template to<std::string>());
        return hybrid::sets(populations, core::hybrid::make_electron_closure(
                                             dict["electrons"]["pressure_closure"]));
    }

    // the values of a field's slice on a patch of layout
    static std::size_t slice_values(Layout_t const& layout, Qty const qty)
        requires(tiled)
    {
        return Grid_t::values(layout, qty);
    }
    static std::size_t slice_values(Layout_t const& layout, Qty const qty)
        requires(!tiled)
    {
        return mkn::kul::math::product(alloc_shape(layout, qty), std::size_t{1});
    }

    // sets laid out on these patches' layouts (a level's local patches, in its order)
    static std::shared_ptr<Sets_t> make_sets(initializer::Dict const& dict,
                                             std::vector<Layout_t> const& layouts)
    {
        auto sets = std::make_shared<Sets_t>(set_specs(dict));
        sets->layout(layouts, [](auto const& l, auto const q) { return slice_values(l, q); });
        return sets;
    }

    // set's field named view_name (a view's own name, as setBuffer checks)
    Storage_t store_(std::string const& set_name, std::string const& view_name, Qty const qty)
        requires(tiled)
    {
        auto const slice = binding_.sets->slice(set_name, binding_.index);
        return Storage_t{view_name, layout, qty, typename Grid_t::Memory{slice.data, slice.size}};
    }
    Storage_t store_(std::string const& set_name, std::string const& view_name, Qty const qty)
        requires(!tiled)
    {
        auto const slice = binding_.sets->slice(set_name, binding_.index);
        return Storage_t{view_name, qty, slice.data, alloc_shape(layout, qty)};
    }
    Storage_t store_(auto const& view, std::string const& set_name)
    {
        return store_(set_name, view.name(), view.physicalQuantity());
    }
    // a vector view's components: set_name_x, _y, _z
    Stores<3> stores_(auto const& view, std::string const& set_name)
    {
        std::array<char const*, 3> constexpr xyz{"_x", "_y", "_z"};
        return mkn::kul::for_N<3, mkn::kul::for_N_R_mode::make_array>([&](auto i) {
            return store_(set_name + xyz[i], view[i].name(), view[i].physicalQuantity());
        });
    }
    // storage without a view, named as its set's fields: name_x, name_y, name_z
    Stores<3> like_(std::string const& name, std::array<Qty, 3> const& qtys)
    {
        std::array<char const*, 3> constexpr xyz{"_x", "_y", "_z"};
        return mkn::kul::for_N<3, mkn::kul::for_N_R_mode::make_array>(
            [&](auto i) { return store_(name + xyz[i], name + xyz[i], qtys[i]); });
    }

    template<typename TensorField, typename Store, std::size_t N>
    static void bind(TensorField& tf, std::array<Store, N>& stores)
    {
        for (std::size_t i = 0; i < N; ++i)
            tf[i].setBuffer(&stores[i]); // Grid overloads operator&: its view
    }

    // a grid for a field view: same name and quantity, not filled (scratch, electron closure)
    static Grid_t grid(auto const& field, Layout_t const& layout)
    {
        return Grid_t{field.name(), layout, field.physicalQuantity()};
    }

    // the electrons' own fields (core::hybrid::electron_fields), owning their grids: a scalar, a
    //  vector (name_x ...) or a symmetric tensor (name_xx ...)
    using ElectronVector_t = core::TensorField<Grid_t, core::HybridQuantity, 1>;
    using ElectronTensor_t = core::TensorField<Grid_t, core::HybridQuantity, 2>;
    using ElectronField    = std::variant<Grid_t, ElectronVector_t, ElectronTensor_t>;

    // one population's data
    struct PopulationData
    {
        PopulationData(HybridPatch& patch, auto& pop, Layout_t const& layout)
            : density{patch.store_(pop.particleDensity(), pop.name() + "_density")}
            , charge_density{patch.store_(pop.chargeDensity(), pop.name() + "_charge_density")}
            , flux{patch.stores_(pop.flux(), pop.name() + "_flux")}
            , domain{core::make_particles<Particles_t>(layout)}
            , patch_ghost{core::make_particles<Particles_t>(layout)}
            , level_ghost{core::make_particles<Particles_t>(layout)}
            , level_ghost_old{core::make_particles<Particles_t>(layout)}
            , level_ghost_new{core::make_particles<Particles_t>(layout)}
            , pack{pop.name(),   &domain,          &patch_ghost,
                   &level_ghost, &level_ghost_old, &level_ghost_new}
        {
            auto&& [F, M, pd, cd, particles] = pop.getCompileTimeResourcesViewList();
            if constexpr (core::is_chunked(Particles_t::layout_mode)
                          and Particles_t::alloc_mode == damn::AllocatorMode::CPU)
            { // the domain's chunks with gaps between them (mutators/chunked.hpp): changes
              //  of cell without a sort (PLAMN_CHUNK_SLACK, a fraction of the particles,
              //  PLAMN_CHUNK_BORDER, the border cells' weight to 1 inside)
                static double const slack  = mkn::kul::env::get_as("PLAMN_CHUNK_SLACK", .1);
                static double const border = mkn::kul::env::get_as("PLAMN_CHUNK_BORDER", 3.);
                domain.set_slack(slack, layout.cells, border);
            }
            bind(F, flux); // M: over scratch grids when computed (simulator_computed.hpp)
            pd.setBuffer(&density);
            cd.setBuffer(&charge_density);
            particles.setBuffer(&pack);
        }

        PopulationData(PopulationData const&) = delete;
        PopulationData(PopulationData&&)      = delete;

        Storage_t density, charge_density;
        Stores<3> flux;
        Particles_t domain, patch_ghost, level_ghost, level_ghost_old, level_ghost_new;
        core::ParticlesPack<Particles_t> pack;
    };

    // in the patch's particle ghost box, periodic images included: the cells other patches
    //  cover, and those another patch holding them owns (the nearest): their level ghost
    //  particles are its alone
    struct Surroundings
    {
        std::vector<Box_t> non_level_ghost;
        std::vector<Box_t> owned_elsewhere;
    };

    // dict: the "simulation" node
    // binding: where its fields are, in its level's sets; none: sets of its own (one patch)
    HybridPatch(Layout_t const& layout_, initializer::Dict const& dict,
                Surroundings const& surroundings, Binding binding = {})
        : layout{layout_}
        , binding_{binding.sets ? std::move(binding) : Binding{make_sets(dict, {layout_}), 0}}
        , em{dict["electromag"]}
        , emPred{"EMPred"}
        , emAvg{"EMAvg"}
        , J{"J", core::HybridQuantity::Vector::J}
        , Bold{"EM_B_old", core::HybridQuantity::Vector::B}
        , ions{dict["ions"]}
        , boxing{std::in_place, layout, surroundings.non_level_ghost}
        , level_ghost_not_owned{surroundings.owned_elsewhere}
        , emE{stores_(em.E, "EM_E")}
        , emB{stores_(em.B, "EM_B")}
        , predE{stores_(emPred.E, "EMPred_E")}
        , predB{stores_(emPred.B, "EMPred_B")}
        , avgE{stores_(emAvg.E, "EMAvg_E")}
        , avgB{stores_(emAvg.B, "EMAvg_B")}
        , Jxyz{stores_(J, "J")}
        , massDensity{store_(ions.massDensity(), "ions_mass_density")}
        , chargeDensity{store_(ions.chargeDensity(), "ions_charge_density")}
        , bulkVelocity{stores_(ions.velocity(), "ions_bulk_velocity")}
        , chargeFlux{stores_(ions.chargeFlux(), "ions_charge_flux")}
        , oldE{like_("EM_E_old", core::HybridQuantity::E())}
        , oldB{like_("EM_B_old", core::HybridQuantity::B())}
        , fluxSumE{like_("EM_fluxSum_E", core::HybridQuantity::E())}
    {
        bind(em.E, emE);
        bind(em.B, emB);
        bind(emPred.E, predE);
        bind(emPred.B, predB);
        bind(emAvg.E, avgE);
        bind(emAvg.B, avgB);
        bind(J, Jxyz);
        bind(Bold, oldB);

        auto&& [bV, M, cd, md, cF] = ions.getCompileTimeResourcesViewList();
        bind(bV, bulkVelocity); // M: over scratch grids when computed
        cd.setBuffer(&chargeDensity);
        md.setBuffer(&massDensity);
        bind(cF, chargeFlux);
        for (auto& pop : ions)
            populations.emplace_back(std::make_unique<PopulationData>(*this, pop, layout));

        // the electrons copy the ions and J views: made once those point at data
        electrons_.emplace(dict["electrons"], ions, J);
        auto&& [moments]        = electrons_->getCompileTimeResourcesViewList();
        auto&& [flux, pressure] = moments.getCompileTimeResourcesViewList();
        auto&& [ve, ions_, J_]  = flux.getCompileTimeResourcesViewList();
        electronVelocity.emplace(stores_(ve, "Ve"));
        electronPressure.emplace(store_(pressure, "Pe"));
        bind(ve, *electronVelocity);
        pressure.setBuffer(&*electronPressure);

        // the electrons' own fields, as the input's closure declares them: the same on every
        //  patch (a fixed grid order, grid_table)
        auto const fields = core::hybrid::electron_fields(
            core::hybrid::make_electron_closure(dict["electrons"]["pressure_closure"]));
        electron_fields.reserve(fields.size());
        for (auto const& f : fields)
            std::visit(core::overloads{
                           [&](core::hybrid::ScalarFieldDescriptor const& d) {
                               electron_fields.emplace_back(std::in_place_type<Grid_t>, d.name,
                                                            layout, d.qty);
                           },
                           [&](core::hybrid::VectorFieldDescriptor const& d) {
                               electron_fields.emplace_back(std::in_place_type<ElectronVector_t>,
                                                            d.name, d.qty, layout);
                           },
                           [&](core::hybrid::TensorFieldDescriptor const& d) {
                               electron_fields.emplace_back(std::in_place_type<ElectronTensor_t>,
                                                            d.name, d.qty, layout);
                           }},
                       f);

        // debug: every value NaN until set, so a point nothing filled is found (Simulator's
        //  check_set_) rather than read
        if constexpr (DAMN_DEBUG)
            for_each_grid([](auto& grid) { grid.fill(std::numeric_limits<double>::quiet_NaN()); });
    }

    // fn(grid) for every grid of the patch
    void for_each_grid(auto&& fn)
    {
        for (auto* grids : {&emE, &emB, &predE, &predB, &avgE, &avgB, &Jxyz, &bulkVelocity,
                            &chargeFlux, &oldE, &oldB, &fluxSumE, &*electronVelocity})
            for (auto& g : *grids)
                fn(g);
        fn(massDensity);
        fn(chargeDensity);
        fn(*electronPressure);
        for_each_electron_grid([&](std::string const&, auto& g) { fn(g); });
        for (auto& pop : populations)
        {
            fn(pop->density);
            fn(pop->charge_density);
            for (auto& g : pop->flux)
                fn(g);
        }
    }

    HybridPatch(HybridPatch const&)            = delete;
    HybridPatch(HybridPatch&&)                 = delete;
    HybridPatch& operator=(HybridPatch const&) = delete;
    HybridPatch& operator=(HybridPatch&&)      = delete;

    MKN_KUL_FN_SIG_RET auto& electrons() { return *electrons_; }

    Layout_t layout;
    // where its fields are (the sets kept alive while it is)
    Binding binding_;

    // views
    Electromag_t em, emPred, emAvg;
    VecField_t J;
    VecField_t Bold; // over oldB
    Ions_t ions;
    std::optional<Boxing_t> boxing; // the mover's: rebox() when the level's patches change
    // the level ghost cells another patch owns: their level ghosts are its (Surroundings)
    std::vector<Box_t> level_ghost_not_owned;

    // the level's other patches changed (a regrid)
    void rebox(Surroundings const& surroundings)
    {
        boxing.emplace(layout, surroundings.non_level_ghost);
        level_ghost_not_owned = surroundings.owned_elsewhere;
    }

    // storage
    Stores<3> emE, emB, predE, predB, avgE, avgB, Jxyz;
    Storage_t massDensity, chargeDensity;
    Stores<3> bulkVelocity, chargeFlux;
    // computed quantities' grids (e.g. the momentum tensor), made on first use, kept
    std::map<std::string, Grid_t> scratch;
    Grid_t& scratch_grid(std::string const& name, core::HybridQuantity::Scalar const qty)
    {
        auto it = scratch.find(name);
        if (it == scratch.end())
            it = scratch.try_emplace(name, name, layout, qty).first;
        return it->second;
    }
    // AMR: E and B at the start of the level's step (prepare_step), for the finer level's time
    // interpolation and the reflux; the time average of E over a coarser step (reflux)
    Stores<3> oldE, oldB, fluxSumE;
    std::vector<std::unique_ptr<PopulationData>> populations;
    std::optional<Stores<3>> electronVelocity;
    std::optional<Storage_t> electronPressure;
    std::vector<ElectronField> electron_fields; // reserved once: never reallocated

    // fn(name, grid) for each grid of the electrons' own fields, in their declared order
    void for_each_electron_grid(auto&& fn)
    {
        for (auto& field : electron_fields)
            std::visit(core::overloads{[&](Grid_t& g) { fn(g.name(), g); },
                                       [&](auto& tf) {
                                           for (auto& g : tf)
                                               fn(g.name(), g);
                                       }},
                       field);
    }
    // an electron field by its index (the closure's Field enum: its declared order and type)
    MKN_KUL_FN_SIG_RET Grid_t& electron_scalar(std::size_t const i)
    {
        return std::get<Grid_t>(electron_fields[i]);
    }
    MKN_KUL_FN_SIG_RET ElectronVector_t& electron_vector(std::size_t const i)
    {
        return std::get<ElectronVector_t>(electron_fields[i]);
    }
    MKN_KUL_FN_SIG_RET ElectronTensor_t& electron_tensor(std::size_t const i)
    {
        return std::get<ElectronTensor_t>(electron_fields[i]);
    }

    // tiled fields: their untiled temporaries while a whole patch operation (damn's schedules)
    //  works on them
    using Untiled_t = amr::UntiledFor_t<Grid_t>;
    Untiled_t untiled;
    // the grids for_each_field_grid moves, in its order, scratch grids apart (see grid_table):
    //  their storage (views untiled, tile sets tiled)
    std::vector<Storage_t*> grid_table_;

private:
    std::optional<Electrons_t> electrons_;
};

namespace detail
{
    // after the fills: a deposit that is a host loop over device memory (tiled GPU) waits for
    //  them, a device deposit follows them on the stream
    template<auto opts>
    void before_host_deposit()
        requires(opts.alloc_mode == damn::AllocatorMode::GPU_UNIFIED
                 and core::is_tiled(opts.layout_mode))
    {
        core::host_waits_for_device<opts.alloc_mode>();
    }
    template<auto opts>
    void before_host_deposit()
        requires(!(opts.alloc_mode == damn::AllocatorMode::GPU_UNIFIED
                   and core::is_tiled(opts.layout_mode)))
    {
    }
} // namespace detail

// what a domain deposit sums into, zeroed per sets object (a cluster of patches: today a level's,
//  and a regrid's new patches'), not per patch: every population set, one fill each
template<auto opts>
void zero_domain_moments(auto& level)
{
    std::vector<typename HybridPatch<opts>::Sets_t*> done;
    level.per_patch([&](auto& patch) {
        auto* const sets = patch.binding_.sets.get();
        if (std::ranges::find(done, sets) != done.end())
            return;
        done.push_back(sets);
        for (auto const& pop : patch.ions)
            sets->zero("pop_" + pop.name());
    });
    detail::before_host_deposit<opts>();
}

} // namespace plamn::models

#endif // PLAMN_MODELS_HYBRID_PATCH_HPP
