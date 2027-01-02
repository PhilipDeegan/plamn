#ifndef PLAMN_MODELS_HYBRID_PATCH_HPP
#define PLAMN_MODELS_HYBRID_PATCH_HPP

// one patch of a hybrid level, its views and the storage under them (its slices of the level's
// sets, LevelSets); the resources damn's schedules may move: doc/models/hybrid/patch.md
// not movable: the views, and the electrons' copies of the ions and J views, point at members

#include "plamn/core/data/electrons/closures.hpp"
#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/models/external_field_def.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"
#include "plamn/core/tuning.hpp"
#include "plamn/plamn_core.hpp"

#include "plamn/models/hybrid/sets.hpp"
#include "plamn/models/level_storage.hpp"

#include "plamn/input/external_field.hpp"
#include "plamn/input/ohm.hpp"
#include "plamn/input/population.hpp"
#include "plamn/input/simulation.hpp"

#include "damn/amr/untiled.hpp"
#include "damn/core/data/grid/field_tiles.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/overloads.hpp"

#include "mkn/kul/dao/one_of.hpp"
#include "mkn/kul/for.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <deque>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace damn::amr
{
template<typename Scalar>
struct SetSpec;
} // namespace damn::amr

namespace plamn::models
{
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
    // the push's: its mover's spec, the caller threads the patches (AoSMapped) or the mover does
    //  (solver/hybrid/advance.hpp)
    static constexpr core::MoverSpec mover_spec         = core::mover_spec<Particles_t>();
    static constexpr bool per_patch_mover               = core::caller_threads_patches<mover_spec>;
    static constexpr core::DepositorSpec depositor_spec = core::depositor_spec<Particles_t>();
    // a level's patches' (pointers) domain moments zeroed, a level operation (its depositor's
    //  domain deposit, through simulator::LevelAccessor): models::zero_domain_moments
    static void zero_domain_moments(auto const& patches);
    using Boxing_t = core::MoverBoxing_t<Particles_t, Layout_t>;
    using Box_t    = damn::core::Box<int, dimension>;

    template<std::size_t N>
    using Grids = std::array<Grid_t, N>;

    // its fields over its slices of the level's sets (models/level_storage.hpp)
    using Qty       = core::HybridQuantity::Scalar;
    using Storage   = PatchStorage<opts, Types, Qty, Particles_t>;
    using Field_t   = Storage::Field_t;
    using Storage_t = Storage::Storage_t;
    using Sets_t    = Storage::Sets_t;
    using Binding   = Storage::Binding;
    template<std::size_t N>
    using Stores = std::array<Storage_t, N>;

    // the sets of this model's patches (models/hybrid/sets.hpp)
    static std::vector<damn::amr::SetSpec<Qty>> set_specs(input::Simulation const& sim,
                                                          bool const over_mhd = false,
                                                          bool const sync     = false,
                                                          bool const reflux   = false)
    {
        std::vector<std::string> populations;
        for (auto const& pop : sim.ions)
            populations.push_back(pop.name);
        auto const& ef     = sim.external_field;
        bool const in_time = ef and ef->mode == core::ExternalFieldType::UserDefined
                             and ef->get<core::ExternalFieldType::UserDefined>().time_derivative;
        return hybrid::sets(populations, core::hybrid::make_electron_closure(sim.electrons),
                            {ef.has_value(), in_time}, over_mhd, sync, reflux ? dimension : 0,
                            sim.ohm.resistivity > 0);
    }

    // sets laid out on these patches' layouts (a level's local patches, in its order); over_mhd:
    //  the level over an MHD level, sync / reflux: its feedback syncs / refluxes
    static std::shared_ptr<Sets_t> make_sets(input::Simulation const& sim,
                                             std::vector<Layout_t> const& layouts,
                                             bool const over_mhd = false, bool const sync = false,
                                             bool const reflux = false)
    {
        return Storage::make_sets(set_specs(sim, over_mhd, sync, reflux), layouts,
                                  core::LevelParticles<Particles_t>{sim.ions.size()});
    }

    // set's field named view_name (a view's own name, as setBuffer checks)
    Storage_t store_(std::string const& set_name, std::string const& view_name, Qty const qty)
    {
        if (auto const [it, in] = fields_.try_emplace(view_name, set_name);
            !in and it->second != set_name)
            throw std::runtime_error("HybridPatch: " + view_name + " over two fields");
        return Storage::store(binding_, layout, set_name, view_name, qty);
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

    // a vector or symmetric tensor of the electrons' own fields: its view over its components'
    //  slices (name_x ..., name_xx ...); not movable, the view points at the stores
    template<typename View, std::size_t N>
    struct ElectronComponents
    {
        ElectronComponents(HybridPatch& patch, std::string const& name, auto const qty)
            : view{name, qty}
            , stores{mkn::kul::for_N<N, mkn::kul::for_N_R_mode::make_array>([&](auto i) {
                auto const component = view[i].name();
                return patch.store_(component, component, view[i].physicalQuantity());
            })}
        {
        }
        ElectronComponents(ElectronComponents const&)            = delete;
        ElectronComponents(ElectronComponents&&)                 = delete;
        ElectronComponents& operator=(ElectronComponents const&) = delete;
        ElectronComponents& operator=(ElectronComponents&&)      = delete;

        View view;
        Stores<N> stores;
    };

    // the electrons' own fields (core::hybrid::electron_fields), over their slices of the
    //  electron_closure set: a scalar, a vector or a symmetric tensor
    using ElectronVector_t = ElectronComponents<VecField_t, 3>;
    using ElectronTensor_t = ElectronComponents<typename Types::SymTensorField_t, 6>;
    using ElectronField    = std::variant<Storage_t, ElectronVector_t, ElectronTensor_t>;

    // one population's data: its moments' storage, where its particle arrays are in the
    //  level's (LevelSets::store)
    struct PopulationData
    {
        PopulationData(HybridPatch& patch, auto& pop, std::size_t const index)
            : names{pop.name()}
            , density{patch.store_(pop.particleDensity(), names.density)}
            , charge_density{patch.store_(pop.chargeDensity(), names.charge_density)}
            , flux{patch.stores_(pop.flux(), pop.name() + "_flux")}
            , particles{&patch.binding_.sets->store(), patch.binding_.index, index}
        {
        }

        PopulationData(PopulationData const&) = delete;
        PopulationData(PopulationData&&)      = delete;

        hybrid::PopulationNames names;
        Storage_t density, charge_density;
        Stores<3> flux;
        core::PopulationParticles<Particles_t> particles;
    };

    // a new array of the patch's: the domain's chunks with gaps between them (chunked layouts,
    //  mutators/chunked.hpp): changes of cell without a sort (on the device: the push's ChunkMove
    //  codes, the device resettle), the gaps the arrival room (core::over_alloc_fraction; the
    //  run's tuning's chunk_border: the border cells' weight to 1 inside). The level
    //  ghosts' gaps in the ghost layer: some cross cells there
    static Particles_t make_particles(Layout_t const& layout, core::ParticleArray const array)
    {
        auto particles = core::make_particles<Particles_t>(layout);
        if constexpr (core::is_chunked(Particles_t::layout_mode))
        {
            auto const border   = core::tuning().chunk_border;
            auto const fraction = core::over_alloc_fraction<Particles_t::layout_mode>();
            if (array == core::ParticleArray::domain)
                particles.set_slack(fraction, layout.cells, border);
            else if constexpr (core::is_tiled(Particles_t::layout_mode))
                if (array != core::ParticleArray::patch_ghost) // the level ghosts' (all three:
                    //  the current one is refilled by copies of the old); an untiled array's
                    //  level ghost sync compacts and sorts, gaps unused
                    particles.set_ghost_slack(fraction, layout.cells, border);
        }
        return particles;
    }

    // in the patch's particle ghost box, periodic images included: the cells other patches
    //  cover, and those another patch holding them owns (the nearest): their level ghost
    //  particles are its alone
    struct Surroundings
    {
        std::vector<Box_t> non_level_ghost;
        std::vector<Box_t> owned_elsewhere;
    };

    // sim: the input, outliving the patch
    // binding: where its fields are, in its level's sets; none: sets of its own (one patch)
    HybridPatch(Layout_t const& layout_, input::Simulation const& sim,
                Surroundings const& surroundings, Binding binding = {})
        : layout{layout_}
        , binding_{binding.sets ? std::move(binding) : Binding{make_sets(sim, {layout_}), 0}}
        , em{"EM"}
        , emPred{"EMPred"}
        , emAvg{"EMAvg"}
        , emIons{binding_.sets->has("EMIons_E_x") ? "EMIons_E" : "EMAvg_E", "EMAvg_B"}
        , J{"J", core::HybridQuantity::Vector::J}
        , Bold{"EM_B_old", core::HybridQuantity::Vector::B}
        , ions{sim.ions}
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
        , oldChargeDensity{store_("ions_charge_density_old", "ions_charge_density_old",
                                  core::HybridQuantity::Scalar::rho)}
        , oldChargeFlux{like_("ions_charge_flux_old", core::HybridQuantity::V())}
    {
        if (binding_.sets->has("EMIons_E_x"))
            ionsE.emplace(stores_(emIons.E, "EMIons_E"));
        if (binding_.sets->has("EM_B0_x"))
        {
            external_Bxyz.emplace(like_("EM_B0", core::HybridQuantity::B()));
            external_B.emplace("EM_B0", core::HybridQuantity::Vector::B);
        }
        if (binding_.sets->has("EM_dB0dt_x"))
        {
            external_dBdtxyz.emplace(like_("EM_dB0dt", core::HybridQuantity::B()));
            external_dBdt.emplace("EM_dB0dt", core::HybridQuantity::Vector::B);
        }

        binding_.sets->store().make(binding_.index, [&](auto const array, std::size_t) {
            return make_particles(layout, array);
        });
        for (std::size_t i = 0; auto& pop : ions)
            populations.emplace_back(std::make_unique<PopulationData>(*this, pop, i++));

        // the electrons copy the ions and J views: bound with the patch's (bind_views_)
        electrons_.emplace(ions, J);
        auto&& [moments]        = electrons_->getCompileTimeResourcesViewList();
        auto&& [flux, pressure] = moments.getCompileTimeResourcesViewList();
        auto&& [ve, ions_, J_]  = flux.getCompileTimeResourcesViewList();
        electronVelocity.emplace(stores_(ve, "Ve"));
        electronPressure.emplace(store_(pressure, "Pe"));

        // the electrons' own fields, as the input's closure declares them: the same on every
        //  patch (a fixed grid order, grid_table)
        auto const fields
            = core::hybrid::electron_fields(core::hybrid::make_electron_closure(sim.electrons));
        for (auto const& f : fields)
            std::visit(damn::core::overloads{
                           [&](core::hybrid::ScalarFieldDescriptor const& d) {
                               electron_fields.emplace_back(std::in_place_type<Storage_t>,
                                                            store_(d.name, d.name, d.qty));
                           },
                           [&](core::hybrid::VectorFieldDescriptor const& d) {
                               electron_fields.emplace_back(std::in_place_type<ElectronVector_t>,
                                                            *this, d.name, d.qty);
                           },
                           [&](core::hybrid::TensorFieldDescriptor const& d) {
                               electron_fields.emplace_back(std::in_place_type<ElectronTensor_t>,
                                                            *this, d.name, d.qty);
                           }},
                       f);

        // the level over an MHD level: its sets have the coupling's
        if (binding_.sets->has(hybrid::mhd_prim_names[0]))
            over_mhd.emplace(
                mkn::kul::for_N<hybrid::mhd_prim_names.size(), mkn::kul::for_N_R_mode::make_array>(
                    [&](auto i) {
                        auto const* name = hybrid::mhd_prim_names[i];
                        return store_(name, name, core::HybridQuantity::Scalar::AllDual);
                    }));
        if (binding_.sets->has(hybrid::mhd_prim_old_names[0]))
            over_mhd_old.emplace(mkn::kul::for_N<hybrid::mhd_prim_old_names.size(),
                                                 mkn::kul::for_N_R_mode::make_array>([&](auto i) {
                auto const* name = hybrid::mhd_prim_old_names[i];
                return store_(name, name, core::HybridQuantity::Scalar::AllDual);
            }));
        if (binding_.sets->has(hybrid::mhd_reflux_names(0)[0]))
            reflux_sums.emplace(
                mkn::kul::for_N<dimension, mkn::kul::for_N_R_mode::make_array>([&](auto d) {
                    auto const names = hybrid::mhd_reflux_names(d);
                    return mkn::kul::for_N<5, mkn::kul::for_N_R_mode::make_array>([&](auto i) {
                        return store_(names[i], names[i], hybrid::mhd_reflux_qty(d));
                    });
                }));
        if (binding_.sets->has(hybrid::mhd_sync_names[0]))
            to_mhd.emplace(
                mkn::kul::for_N<hybrid::mhd_sync_names.size(), mkn::kul::for_N_R_mode::make_array>(
                    [&](auto i) {
                        auto const* name = hybrid::mhd_sync_names[i];
                        return store_(name, name, core::HybridQuantity::Scalar::AllDual);
                    }));

        bind_views_();

        // debug: every value NaN until set, so a point nothing filled is found (HybridLevel's
        //  check_set) rather than read
        if constexpr (DAMN_DEBUG)
            for_each_grid([](auto& grid) { grid.fill(std::numeric_limits<double>::quiet_NaN()); });
    }

    // fn(grid) for every grid of the patch
    void for_each_grid(auto&& fn)
    {
        for (auto* grids :
             {&emE, &emB, &predE, &predB, &avgE, &avgB, &Jxyz, &bulkVelocity, &chargeFlux, &oldE,
              &oldB, &fluxSumE, &oldChargeFlux, &*electronVelocity})
            for (auto& g : *grids)
                fn(g);
        for (auto* grids : {&external_Bxyz, &external_dBdtxyz})
            if (*grids)
                for (auto& g : **grids)
                    fn(g);
        if (ionsE)
            for (auto& g : *ionsE)
                fn(g);
        fn(massDensity);
        fn(chargeDensity);
        fn(oldChargeDensity);
        fn(*electronPressure);
        for_each_electron_grid([&](std::string const&, auto& g) { fn(g); });
        for (auto& pop : populations)
        {
            fn(pop->density);
            fn(pop->charge_density);
            for (auto& g : pop->flux)
                fn(g);
        }
        if (over_mhd)
            for (auto& g : *over_mhd)
                fn(g);
        if (over_mhd_old)
            for (auto& g : *over_mhd_old)
                fn(g);
        if (to_mhd)
            for (auto& g : *to_mhd)
                fn(g);
        if (reflux_sums)
            for (auto& faces : *reflux_sums)
                for (auto& g : faces)
                    fn(g);
    }

    // its storage over the slot's slices where its sets lay them out now, its views over its
    //  storage: after the sets moved its values (LevelSets::take packing), before it is used
    void bind()
    {
        for_each_grid(
            [&](Storage_t& g) { Storage::restore(g, binding_, layout, fields_.at(g.name())); });
        for (std::size_t i = 0; auto& pop : populations)
            pop->particles = {&binding_.sets->store(), binding_.index, i++};
        bind_views_();
    }

    // the sets' field a view of the patch is over (a vector's: its components' less _x)
    MKN_KUL_FN_SIG_RET std::string const& set_field(std::string const& view_name) const
    {
        return fields_.at(view_name);
    }
    MKN_KUL_FN_SIG_RET std::string vector_field(auto const& view) const
    {
        auto const& x = set_field(view[0].name());
        return x.substr(0, x.size() - 2);
    }

    HybridPatch(HybridPatch const&)            = delete;
    HybridPatch(HybridPatch&&)                 = delete;
    HybridPatch& operator=(HybridPatch const&) = delete;
    HybridPatch& operator=(HybridPatch&&)      = delete;

    MKN_KUL_FN_SIG_RET auto& electrons() { return *electrons_; }

    // population pop's array on the patch
    MKN_KUL_FN_SIG_RET Particles_t& particles(core::ParticleArray const array,
                                              std::size_t const pop)
    {
        return binding_.sets->store().at(array, binding_.index, pop);
    }

    Layout_t layout;
    // where its fields are (the sets kept alive while it is)
    Binding binding_;
    // each storage's field in the sets, by its (view's) name: before the storage, made with it
    std::unordered_map<std::string, std::string> fields_;

    // views
    Electromag_t em, emPred, emAvg;
    // what the ions are pushed with: emAvg's B, and E its E less the friction on the electrons
    //  (E - eta J) under resistivity, else emAvg's E (core/numerics/ion_friction)
    Electromag_t emIons;
    VecField_t J;
    VecField_t Bold; // over oldB
    // the input's external field (core/models/external_field.hpp): B0, and dB0/dt when it
    //  depends on time, over external_Bxyz, external_dBdtxyz; none without one
    std::optional<VecField_t> external_B, external_dBdt;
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
    std::optional<Stores<3>> ionsE; // emIons' E under resistivity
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
    // the ion charge density and flux at the start of the level's step (prepare_step), for the
    //  finer level's level ghosts' time interpolation
    Storage_t oldChargeDensity;
    Stores<3> oldChargeFlux;
    // the external field's (external_field set), when the input has one
    std::optional<Stores<3>> external_Bxyz, external_dBdtxyz;
    std::vector<std::unique_ptr<PopulationData>> populations;
    std::optional<Stores<3>> electronVelocity;
    std::optional<Storage_t> electronPressure;
    std::deque<ElectronField> electron_fields; // emplaced in place, never moved
    // over an MHD level: its primitives (hybrid::mhd_prim_names), refined each coarser step
    std::optional<std::array<Storage_t, hybrid::mhd_prim_names.size()>> over_mhd;
    // and its density and velocity at the coarser step's start (hybrid::mhd_prim_old_names)
    std::optional<std::array<Storage_t, hybrid::mhd_prim_old_names.size()>> over_mhd_old;
    // and its feedback syncs: the state it gives MHD (hybrid::mhd_sync_names)
    std::optional<std::array<Storage_t, hybrid::mhd_sync_names.size()>> to_mhd;
    // and its feedback refluxes: its flux sums per direction (hybrid::mhd_reflux_names(d))
    std::optional<std::array<std::array<Storage_t, 5>, dimension>> reflux_sums;

    // fn(name, grid) for each grid of the electrons' own fields, in their declared order
    void for_each_electron_grid(auto&& fn)
    {
        for (auto& field : electron_fields)
            std::visit(damn::core::overloads{[&](Storage_t& g) { fn(g.name(), g); },
                                             [&](auto& components) {
                                                 for (auto& g : components.stores)
                                                     fn(g.name(), g);
                                             }},
                       field);
    }
    // an electron field by its index (the closure's Field enum: its declared order and type)
    MKN_KUL_FN_SIG_RET Storage_t& electron_scalar(std::size_t const i)
    {
        return std::get<Storage_t>(electron_fields[i]);
    }
    MKN_KUL_FN_SIG_RET auto& electron_vector(std::size_t const i)
    {
        return std::get<ElectronVector_t>(electron_fields[i]).view;
    }
    MKN_KUL_FN_SIG_RET auto& electron_tensor(std::size_t const i)
    {
        return std::get<ElectronTensor_t>(electron_fields[i]).view;
    }

    // tiled fields: their untiled temporaries while a whole patch operation (damn's schedules)
    //  works on them
    using Untiled_t = damn::amr::UntiledFor_t<Grid_t>;
    Untiled_t untiled;
    // the ions' push E's (solver/hybrid/advance.hpp ion_push_field_level, tiled, resistive): its
    //  own, the push runs while other stages lease untiled
    Untiled_t ion_push_untiled;
    // the grids for_each_field_grid moves, in its order, scratch grids apart (see grid_table):
    //  their storage (views untiled, tile sets tiled)
    std::vector<Storage_t*> grid_table_;

private:
    // every view over its storage (the electrons' copies of the ions and J views too)
    void bind_views_()
    {
        bind(em.E, emE);
        bind(em.B, emB);
        bind(emPred.E, predE);
        bind(emPred.B, predB);
        bind(emAvg.E, avgE);
        bind(emAvg.B, avgB);
        bind(emIons.E, ionsE ? *ionsE : avgE);
        bind(emIons.B, avgB);
        bind(J, Jxyz);
        bind(Bold, oldB);
        if (external_B)
            bind(*external_B, *external_Bxyz);
        if (external_dBdt)
            bind(*external_dBdt, *external_dBdtxyz);
        bind_ions_(ions);

        auto&& [moments]        = electrons_->getCompileTimeResourcesViewList();
        auto&& [flux, pressure] = moments.getCompileTimeResourcesViewList();
        auto&& [ve, ions_, J_]  = flux.getCompileTimeResourcesViewList();
        bind_ions_(ions_);
        bind(J_, Jxyz);
        bind(ve, *electronVelocity);
        pressure.setBuffer(&*electronPressure);
        for (auto& field : electron_fields)
            std::visit(damn::core::overloads{
                           [](Storage_t&) {},
                           [](auto& components) { bind(components.view, components.stores); }},
                       field);
    }

    // ions' views over the patch's ion storage (M, the momentum tensor: over scratch grids when
    //  computed, solver/hybrid/computed.hpp)
    void bind_ions_(Ions_t& of)
    {
        auto&& [bV, M, cd, md, cF] = of.getCompileTimeResourcesViewList();
        bind(bV, bulkVelocity);
        cd.setBuffer(&chargeDensity);
        md.setBuffer(&massDensity);
        bind(cF, chargeFlux);
        for (std::size_t i = 0; auto& pop : of)
        {
            auto& data                      = *populations[i++];
            auto&& [F, PM, pd, pcd, arrays] = pop.getCompileTimeResourcesViewList();
            bind(F, data.flux);
            pd.setBuffer(&data.density);
            pcd.setBuffer(&data.charge_density);
            arrays.setBuffer(&data.particles);
        }
    }

    std::optional<Electrons_t> electrons_;
};
} // namespace plamn::models


namespace plamn::models::detail
{
// after the fills: a deposit that is a host loop over device memory (tiled GPU) waits for
//  them, a device deposit follows them on the stream
template<auto opts>
void before_host_deposit()
    requires(opts.alloc_mode == damn::AllocatorMode::GPU_UNIFIED
             and core::tiles_fields(opts.layout_mode))
{
    damn::core::host_waits_for_device<opts.alloc_mode>();
}
template<auto opts>
void before_host_deposit()
    requires(!(opts.alloc_mode == damn::AllocatorMode::GPU_UNIFIED
               and core::tiles_fields(opts.layout_mode)))
{
}
} // namespace plamn::models::detail


namespace plamn::models
{
// what a domain deposit sums into, of a level's patches (pointers), zeroed per sets object (a
//  cluster of patches: a level's, and a regrid's new patches' when they did not fit it), not per
//  patch: every population set, one fill each
template<auto opts>
void zero_domain_moments(auto const& patches)
{
    using Sets_t = HybridPatch<opts>::Sets_t;
    // per sets: its patches here and its used slots; a sets object they fill one fill a set,
    //  else their slices only (a coupling cluster shares the level's sets with the other)
    struct Count
    {
        Sets_t* sets;
        std::size_t here = 0, used = 0;
    };
    thread_local std::vector<Count> counts;
    counts.clear();
    for (auto const& patch : patches)
    {
        auto* const s = patch->binding_.sets.get();
        auto it       = std::ranges::find(counts, s, &Count::sets);
        if (it == counts.end())
        {
            it = counts.insert(counts.end(), {s});
            for (std::size_t slot = 0; slot < s->slots(); ++slot)
                it->used += s->used(slot);
        }
        ++it->here;
    }
    for (auto const& c : counts)
        if (c.here == c.used)
            for (auto const& pop : patches.front()->ions)
                c.sets->zero("pop_" + pop.name());
    for (auto const& patch : patches)
        if (auto const& c = *std::ranges::find(counts, patch->binding_.sets.get(), &Count::sets);
            c.here != c.used)
            for (auto const& pop : patch->ions)
                c.sets->zero("pop_" + pop.name(), patch->binding_.index);
    detail::before_host_deposit<opts>();
}

template<auto opts>
void HybridPatch<opts>::zero_domain_moments(auto const& patches)
{
    models::zero_domain_moments<opts>(patches);
}
} // namespace plamn::models

#endif // PLAMN_MODELS_HYBRID_PATCH_HPP
