#ifndef PLAMN_MODELS_FULLY_KINETIC_PATCH_HPP
#define PLAMN_MODELS_FULLY_KINETIC_PATCH_HPP

// one patch of a fully kinetic level, its views and the storage under them (its slices of the
//  level's sets): every species particles, ions and electrons each in arrays of their own type
//  (SimOpts::species): doc/models/fully_kinetic/patch.md
// not movable: the views point at members

#include "plamn/core/data/ions/ion_population/ion_population.hpp"
#include "plamn/core/data/ions/ions.hpp"
#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/models/external_field_def.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"
#include "plamn/core/tuning.hpp"
#include "plamn/plamn_core.hpp"

#include "plamn/models/fully_kinetic/sets.hpp"
#include "plamn/models/level_storage.hpp"

#include "plamn/input/external_field.hpp"
#include "plamn/input/population.hpp"
#include "plamn/input/simulation.hpp"

#include "damn/amr/untiled.hpp"
#include "damn/core/geometry/box.hpp"

#include "mkn/kul/dao/one_of.hpp"
#include "mkn/kul/for.hpp"

#include <array>
#include <cstddef>
#include <format>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace damn::amr
{
template<typename Scalar>
struct SetSpec;
} // namespace damn::amr

namespace plamn::models
{

// the input's populations by species: charge above 0 ions, below electrons, each in the input's
//  order (the populations of a species are its arrays' in the level's, LevelParticles)
struct FKSpecies
{
    std::vector<input::Population> ions, electrons;

    MKN_KUL_FN_SIG_RET static FKSpecies of(std::vector<input::Population> const& populations);
    // every population's name, the ions' then the electrons'
    MKN_KUL_FN_SIG_RET std::vector<std::string> names() const;
};

template<auto opts>
struct FKPatch
{
    using Types            = core::PLAMN_Types<opts>::Hybrid;
    using Layout_t         = Types::Layout_t;
    using Grid_t           = Types::Grid_t;
    using VecField_t       = Types::VecField_t;
    using SymTensorField_t = Types::SymTensorField_t;
    using Electromag_t     = Types::Electromag_t;
    using field_type       = std::remove_cvref_t<decltype(std::declval<VecField_t&>()[0])>;

    auto static constexpr dimension            = Layout_t::dimension;
    auto static constexpr field_ghost_width    = Layout_t::ghost_width;
    auto static constexpr particle_ghost_width = Layout_t::options.particle_ghost_width;

    using IonParticles_t      = Types::IonParticles_t;
    using ElectronParticles_t = Types::ElectronParticles_t;
    // the species' index in the level's particle arrays (LevelSets::store<S>)
    static constexpr std::size_t ion_species = 0, electron_species = 1;

    using Box_t = damn::core::Box<int, dimension>;

    using Qty       = core::HybridQuantity::Scalar;
    using Storage   = PatchStorage<opts, Types, Qty, IonParticles_t, ElectronParticles_t>;
    using Field_t   = Storage::Field_t;
    using Storage_t = Storage::Storage_t;
    using Sets_t    = Storage::Sets_t;
    using Binding   = Storage::Binding;
    template<std::size_t N>
    using Stores = std::array<Storage_t, N>;

    // a species' data on the patch: its populations and totals as the movers and depositors take
    //  them (core::Ions), the storage under them, its mover's boxing; S: its index
    template<typename Particles, std::size_t S>
    struct Species;
    using Ions_t      = Species<IonParticles_t, ion_species>;
    using Electrons_t = Species<ElectronParticles_t, electron_species>;

    static std::vector<damn::amr::SetSpec<Qty>> set_specs(input::Simulation const& sim,
                                                          FKSpecies const& species);
    // sets laid out on these patches' layouts (a level's local patches, in its order)
    static std::shared_ptr<Sets_t> make_sets(input::Simulation const& sim, FKSpecies const& species,
                                             std::vector<Layout_t> const& layouts);

    // in the patch's particle ghost box, periodic images included: the cells other patches
    //  cover (the movers' boxings)
    struct Surroundings
    {
        std::vector<Box_t> non_level_ghost;
    };

    // sim, species: the input and the model's species, outliving the patch
    // binding: where its fields are, in its level's sets; none: sets of its own (one patch)
    FKPatch(Layout_t const& layout_, input::Simulation const& sim, FKSpecies const& species,
            Surroundings const& surroundings, Binding binding = {});

    FKPatch(FKPatch const&)            = delete;
    FKPatch(FKPatch&&)                 = delete;
    FKPatch& operator=(FKPatch const&) = delete;
    FKPatch& operator=(FKPatch&&)      = delete;

    // fn(species) for the ions, then the electrons
    void for_each_species(auto&& fn)
    {
        fn(ions);
        fn(electrons);
    }
    // species S: the ions (ion_species) or the electrons (electron_species)
    template<std::size_t S>
    MKN_KUL_FN_SIG_RET auto& species()
    {
        if constexpr (S == ion_species)
            return ions;
        else
            return electrons;
    }
    // fn(grid) for every grid of the patch
    void for_each_grid(auto&& fn);
    // its storage over the slot's slices where its sets lay them out now, its views over its
    //  storage: after the sets moved its values (LevelSets::take packing), before it is used
    void bind();
    // the level's other patches changed (a regrid)
    void rebox(Surroundings const& surroundings);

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

    Layout_t layout;
    // where its fields are (the sets kept alive while it is)
    Binding binding_;
    // each storage's field in the sets, by its (view's) name: before the storage, made with it
    std::unordered_map<std::string, std::string> fields_;

    // views: B^n and E^{n-1/2} (em), the push's B^{n+1/2} and E^{n+1/2} (em_half: E over em's)
    Electromag_t em, em_half;
    VecField_t J;
    // the input's external field: B0, and dB0/dt when it depends on time; none without one
    std::optional<VecField_t> external_B, external_dBdt;

    // storage
    Stores<3> emE, emB, halfB, Jxyz;
    // em_half's E: emE's slices again, under em_half's view names (not a resource of its own)
    Stores<3> halfE;
    Storage_t rho;
    std::optional<Stores<3>> external_Bxyz, external_dBdtxyz;

    // tiled fields: their untiled temporaries while a whole patch operation (damn's schedules)
    //  works on them
    using Untiled_t = damn::amr::UntiledFor_t<Grid_t>;
    Untiled_t untiled;
    // the grids for_each_field_grid moves, in its order (see grid_table): their storage
    std::vector<Storage_t*> grid_table_;

    // set's field named view_name (a view's own name, as setBuffer checks)
    Storage_t store_(std::string const& set_name, std::string const& view_name, Qty const qty);
    Storage_t store_(auto const& view, std::string const& set_name)
    {
        return store_(set_name, view.name(), view.physicalQuantity());
    }
    // a vector view's components: set_name_x, _y, _z
    Stores<3> stores_(auto const& view, std::string const& set_name);
    // storage without a view, named as its set's fields: name_x, name_y, name_z
    Stores<3> like_(std::string const& name, std::array<Qty, 3> const& qtys);

    template<typename TensorField, typename Store, std::size_t N>
    static void bind(TensorField& tf, std::array<Store, N>& stores)
    {
        for (std::size_t i = 0; i < N; ++i)
            tf[i].setBuffer(&stores[i]); // Grid overloads operator&: its view
    }

    // a new array of the patch's: chunked, the domain's chunks with gaps between them, as a
    //  hybrid patch's (HybridPatch::make_particles)
    template<typename Particles>
    static Particles make_particles(Layout_t const& layout, core::ParticleArray array);

    // after the storage above: made over the patch's stores
    Ions_t ions;
    Electrons_t electrons;

private:
    void bind_views_();
};


template<auto opts>
template<typename Particles, std::size_t S>
struct FKPatch<opts>::Species
{
    using Particles_t   = Particles;
    using Population_t  = core::IonPopulation<Particles, VecField_t, SymTensorField_t>;
    using Populations_t = core::Ions<Population_t, Layout_t>;
    using Boxing_t      = core::MoverBoxing_t<Particles, Layout_t>;
    static constexpr std::size_t index                  = S;
    static constexpr core::MoverSpec mover_spec         = core::mover_spec<Particles>();
    static constexpr bool per_patch_mover               = core::caller_threads_patches<mover_spec>;
    static constexpr core::DepositorSpec depositor_spec = core::depositor_spec<Particles>();

    // one population's moments' storage, where its particle arrays are in the level's
    struct PopulationData
    {
        PopulationData(FKPatch& patch, auto& pop, std::size_t const pop_index)
            : density{patch.store_(pop.particleDensity(), pop.name() + "_density")}
            , charge_density{patch.store_(pop.chargeDensity(), pop.name() + "_charge_density")}
            , flux{patch.stores_(pop.flux(), pop.name() + "_flux")}
            , particles{&patch.binding_.sets->template store<S>(), patch.binding_.index, pop_index}
        {
        }
        PopulationData(PopulationData const&) = delete;
        PopulationData(PopulationData&&)      = delete;

        Storage_t density, charge_density;
        Stores<3> flux;
        core::PopulationParticles<Particles> particles;
    };

    // name: the species' (its totals' names, fully_kinetic::totals_name)
    Species(FKPatch& patch, std::string const& name, std::vector<input::Population> const& input,
            Surroundings const& surroundings)
        : populations{input, name}
        , massDensity{patch.store_(populations.massDensity(),
                                   fully_kinetic::totals_name(name, "mass_density"))}
        , chargeDensity{patch.store_(populations.chargeDensity(),
                                     fully_kinetic::totals_name(name, "charge_density"))}
        , bulkVelocity{patch.stores_(populations.velocity(),
                                     fully_kinetic::totals_name(name, "bulk_velocity"))}
        , chargeFlux{patch.stores_(populations.chargeFlux(),
                                   fully_kinetic::totals_name(name, "charge_flux"))}
        , boxing{std::in_place, patch.layout, surroundings.non_level_ghost}
    {
        for (std::size_t i = 0; auto& pop : populations)
            data.emplace_back(std::make_unique<PopulationData>(patch, pop, i++));
    }
    Species(Species const&)            = delete;
    Species(Species&&)                 = delete;
    Species& operator=(Species const&) = delete;
    Species& operator=(Species&&)      = delete;

    // population pop's array on the patch
    MKN_KUL_FN_SIG_RET Particles& particles(FKPatch& patch, core::ParticleArray const array,
                                            std::size_t const pop)
    {
        return patch.binding_.sets->template store<S>().at(array, patch.binding_.index, pop);
    }

    void for_each_grid(auto&& fn)
    {
        fn(massDensity);
        fn(chargeDensity);
        for (auto* grids : {&bulkVelocity, &chargeFlux})
            for (auto& g : *grids)
                fn(g);
        for (auto& pop : data)
        {
            fn(pop->density);
            fn(pop->charge_density);
            for (auto& g : pop->flux)
                fn(g);
        }
    }

    // its views over its storage
    void bind_views(FKPatch& patch)
    {
        auto&& [bV, M, cd, md, cF] = populations.getCompileTimeResourcesViewList();
        bind(bV, bulkVelocity);
        cd.setBuffer(&chargeDensity);
        md.setBuffer(&massDensity);
        bind(cF, chargeFlux);
        for (std::size_t i = 0; auto& pop : populations)
        {
            auto& d     = *data[i];
            d.particles = {&patch.binding_.sets->template store<S>(), patch.binding_.index, i};
            auto&& [F, PM, pd, pcd, arrays] = pop.getCompileTimeResourcesViewList();
            bind(F, d.flux);
            pd.setBuffer(&d.density);
            pcd.setBuffer(&d.charge_density);
            arrays.setBuffer(&d.particles);
            ++i;
        }
    }

    Populations_t populations;
    Storage_t massDensity, chargeDensity;
    Stores<3> bulkVelocity, chargeFlux;
    std::vector<std::unique_ptr<PopulationData>> data;
    std::optional<Boxing_t> boxing; // the mover's: rebox() when the level's patches change
};


inline FKSpecies FKSpecies::of(std::vector<input::Population> const& populations)
{
    FKSpecies species;
    for (auto const& pop : populations)
    {
        if (pop.charge == 0 or !(pop.mass > 0))
            throw std::runtime_error("fully kinetic: population " + pop.name
                                     + " needs a non zero charge and a positive mass");
        if (pop.name == "ions" or pop.name == "electrons") // the species' totals' names
            throw std::runtime_error("fully kinetic: a population named " + pop.name
                                     + ", the species' name");
        (pop.charge > 0 ? species.ions : species.electrons).push_back(pop);
    }
    if (species.electrons.empty())
        throw std::runtime_error("fully kinetic: no population of negative charge (electrons)");
    if (species.ions.empty())
        throw std::runtime_error("fully kinetic: no population of positive charge (ions)");
    return species;
}

inline std::vector<std::string> FKSpecies::names() const
{
    std::vector<std::string> out;
    for (auto const* of : {&ions, &electrons})
        for (auto const& pop : *of)
            out.push_back(pop.name);
    return out;
}


template<auto opts>
std::vector<damn::amr::SetSpec<typename FKPatch<opts>::Qty>>
FKPatch<opts>::set_specs(input::Simulation const& sim, FKSpecies const& species)
{
    auto const& ef     = sim.external_field;
    bool const in_time = ef and ef->mode == core::ExternalFieldType::UserDefined
                         and ef->get<core::ExternalFieldType::UserDefined>().time_derivative;
    return fully_kinetic::sets(species.names(), {ef.has_value(), in_time});
}

template<auto opts>
std::shared_ptr<typename FKPatch<opts>::Sets_t>
FKPatch<opts>::make_sets(input::Simulation const& sim, FKSpecies const& species,
                         std::vector<Layout_t> const& layouts)
{
    return Storage::make_sets(set_specs(sim, species), layouts,
                              core::LevelParticles<IonParticles_t>{species.ions.size()},
                              core::LevelParticles<ElectronParticles_t>{species.electrons.size()});
}

template<auto opts>
FKPatch<opts>::FKPatch(Layout_t const& layout_, input::Simulation const& sim,
                       FKSpecies const& species, Surroundings const& surroundings, Binding binding)
    : layout{layout_}
    , binding_{binding.sets ? std::move(binding) : Binding{make_sets(sim, species, {layout_}), 0}}
    , em{"EM"}
    , em_half{"EMHalf"}
    , J{"J", core::HybridQuantity::Vector::J}
    , emE{stores_(em.E, "EM_E")}
    , emB{stores_(em.B, "EM_B")}
    , halfB{stores_(em_half.B, "EM_B_half")}
    , Jxyz{stores_(J, "J")}
    , halfE{stores_(em_half.E, "EM_E")}
    , rho{store_("rho", "rho", core::HybridQuantity::Scalar::rho)}
    , ions{*this, "ions", species.ions, surroundings}
    , electrons{*this, "electrons", species.electrons, surroundings}
{
    for_each_species([&](auto& s) {
        using Particles_t = std::remove_cvref_t<decltype(s)>::Particles_t;
        binding_.sets->template store<std::remove_cvref_t<decltype(s)>::index>().make(
            binding_.index, [&](auto const array, std::size_t) {
                return make_particles<Particles_t>(layout, array);
            });
    });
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
    bind_views_();

    // debug: every value NaN until set, so a point nothing filled is found rather than read
    if constexpr (DAMN_DEBUG)
        for_each_grid([](auto& grid) { grid.fill(std::numeric_limits<double>::quiet_NaN()); });
}

template<auto opts>
void FKPatch<opts>::for_each_grid(auto&& fn)
{
    for (auto* grids : {&emE, &emB, &halfB, &Jxyz})
        for (auto& g : *grids)
            fn(g);
    fn(rho);
    for (auto* grids : {&external_Bxyz, &external_dBdtxyz})
        if (*grids)
            for (auto& g : **grids)
                fn(g);
    for_each_species([&](auto& s) { s.for_each_grid(fn); });
}

template<auto opts>
void FKPatch<opts>::bind()
{
    auto const restore
        = [&](Storage_t& g) { Storage::restore(g, binding_, layout, fields_.at(g.name())); };
    for_each_grid(restore);
    for (auto& g : halfE)
        restore(g);
    bind_views_();
}

template<auto opts>
void FKPatch<opts>::rebox(Surroundings const& surroundings)
{
    for_each_species([&](auto& s) { s.boxing.emplace(layout, surroundings.non_level_ghost); });
}

template<auto opts>
FKPatch<opts>::Storage_t FKPatch<opts>::store_(std::string const& set_name,
                                               std::string const& view_name, Qty const qty)
{
    if (auto const [it, in] = fields_.try_emplace(view_name, set_name);
        !in and it->second != set_name)
        throw std::runtime_error("FKPatch: " + view_name + " over two fields");
    return Storage::store(binding_, layout, set_name, view_name, qty);
}

template<auto opts>
FKPatch<opts>::template Stores<3> FKPatch<opts>::stores_(auto const& view,
                                                         std::string const& set_name)
{
    std::array<char const*, 3> constexpr xyz{"_x", "_y", "_z"};
    return mkn::kul::for_N<3, mkn::kul::for_N_R_mode::make_array>([&](auto i) {
        return store_(set_name + xyz[i], view[i].name(), view[i].physicalQuantity());
    });
}

template<auto opts>
FKPatch<opts>::template Stores<3> FKPatch<opts>::like_(std::string const& name,
                                                       std::array<Qty, 3> const& qtys)
{
    std::array<char const*, 3> constexpr xyz{"_x", "_y", "_z"};
    return mkn::kul::for_N<3, mkn::kul::for_N_R_mode::make_array>(
        [&](auto i) { return store_(name + xyz[i], name + xyz[i], qtys[i]); });
}

template<auto opts>
template<typename Particles>
Particles FKPatch<opts>::make_particles(Layout_t const& layout, core::ParticleArray const array)
{
    static_assert(!core::is_tiled(Particles::layout_mode),
                  "fully kinetic: tiled particle layouts to come");
    auto particles = core::make_particles<Particles>(layout);
    if constexpr (core::is_chunked(Particles::layout_mode))
        if (array == core::ParticleArray::domain)
            particles.set_slack(core::over_alloc_fraction<Particles::layout_mode>(), layout.cells,
                                core::tuning().chunk_border);
    return particles;
}

template<auto opts>
void FKPatch<opts>::bind_views_()
{
    bind(em.E, emE);
    bind(em.B, emB);
    bind(em_half.E, halfE);
    bind(em_half.B, halfB);
    bind(J, Jxyz);
    if (external_B)
        bind(*external_B, *external_Bxyz);
    if (external_dBdt)
        bind(*external_dBdt, *external_dBdtxyz);
    for_each_species([&](auto& s) { s.bind_views(*this); });
}

} // namespace plamn::models

#endif // PLAMN_MODELS_FULLY_KINETIC_PATCH_HPP
