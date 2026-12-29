#ifndef PLAMN_CORE_INCLUDE_HPP
#define PLAMN_CORE_INCLUDE_HPP

#include "plamn/core/data/electromag/electromag.hpp"
#include "plamn/core/data/electrons/electrons.hpp"
#include "plamn/core/data/ions/ion_population/ion_population.hpp"
#include "plamn/core/data/ions/ions.hpp"
#include "plamn/core/data/ions/particle_initializers/maxwellian_particle_initializer.hpp"
#include "plamn/core/data/ions/particle_initializers/particle_initializer_factory.hpp"
#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/models/options/hybrid_options.hpp"
#include "plamn/core/models/options/mhd_options.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"
#include "plamn/core/models/quantities/mhd_quantities.hpp"

#include "damn/core/data/grid/field.hpp"
#include "damn/core/data/grid/field_tiles.hpp"
#include "damn/core/data/grid/grid.hpp"
#include "damn/core/data/grid/grid_tiles.hpp"
#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/data/grid/tensorfield.hpp"
#include "damn/core/data/grid/vecfield.hpp"
#include "damn/core/data/ndarray/ndarray_vector.hpp"
#include "damn/core/def/damn_config.hpp" // IWYU pragma: keep

#include "dict.hpp"

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace plamn::core
{

using field_value_type = double;


template<typename Layout_t, auto L_, auto A_>
struct UsingResolver
{
    bool static constexpr c_ordering = true;
    auto static constexpr dimension  = Layout_t::dimension;

    using Scalar  = decltype(Layout_t::options)::FieldOptions::Scalar;
    using Array_t = damn::core::NdArrayVector<dimension, field_value_type, c_ordering, A_>;
    using Grid_t  = damn::core::Grid<Array_t, Scalar>;
    using Field_t = damn::core::Field<dimension, Scalar, field_value_type, A_>;
};

template<typename Layout_t, auto L_, auto A_>
    requires(tiles_fields(L_))
struct UsingResolver<Layout_t, L_, A_>
{
    bool static constexpr c_ordering = true;
    auto static constexpr dimension  = Layout_t::dimension;

    using Scalar         = decltype(Layout_t::options)::FieldOptions::Scalar;
    using base_types     = UsingResolver<Layout_t, LayoutMode::AoS, A_>;
    using Grid_base_type = base_types::Grid_t;
    using Field_base_type
        = damn::core::basic::Field<damn::core::FieldOpts<Scalar, field_value_type>{dimension, A_}>;
    using Grid_t  = damn::core::GridTileSet<Layout_t, Grid_base_type, Field_base_type>;
    using Field_t = damn::core::FieldTileSet<Layout_t, Grid_base_type, Field_base_type>;
};


template<auto opts_>
struct PLAMN_Types
{
    auto static constexpr dimension      = opts_.dimension;
    auto static constexpr layout_mode    = opts_.layout_mode;
    auto static constexpr allocator_mode = opts_.alloc_mode;

    struct Hybrid
    {
        auto static constexpr opts           = opts_;
        auto static constexpr field_options  = HybridFieldOptions<opts>{};
        auto static constexpr hybrid_options = HybridOptions<field_options>{};
        using Layout_t                       = damn::core::PatchLayout<hybrid_options>;

        using Resolver_t = UsingResolver<Layout_t, layout_mode, allocator_mode>;

        using Array_t = damn::core::NdArrayVector<dimension, field_value_type,
                                                  Resolver_t::c_ordering, allocator_mode>;

        using Grid_t  = Resolver_t::Grid_t;  // layout dependent
        using Field_t = Resolver_t::Field_t; // layout dependent

        using VecField_t       = damn::core::VecField<Field_t, HybridQuantity>;
        using SymTensorField_t = damn::core::SymTensorField<Field_t, HybridQuantity>;
        using Electromag_t     = Electromag<VecField_t>;

        using Particle_t = Particle<dimension>;

        // per species (SimOpts::species): electrons for fully kinetic electrons, unused until then
        template<ParticleSpec spec>
        using SpeciesParticles_t = Particles<ParticlesOptions{.dim          = dimension,
                                                              .layout_mode  = layout_mode,
                                                              .storage_mode = StorageMode::VECTOR,
                                                              .alloc_mode   = allocator_mode,
                                                              .particle     = spec}>;

        static_assert(opts.species.ions.valid() and opts.species.electrons.valid(),
                      "SimOpts::species: an encoding / byte count kul has not");

        using IonParticles_t      = SpeciesParticles_t<opts.species.ions>;
        using ElectronParticles_t = SpeciesParticles_t<opts.species.electrons>;

        using Particles_t = IonParticles_t;

        using ParticleAoS_t = Particles_t;

        using MaxwellianParticleInitializer_t
            = MaxwellianParticleInitializer<Particles_t, Layout_t>;
        using IonPopulation_t = IonPopulation<Particles_t, VecField_t, SymTensorField_t>;
        using Ions_t          = Ions<IonPopulation_t, Layout_t>;
        using Electrons_t     = Electrons<Ions_t>;

        using ParticleInitializerFactory_t = ParticleInitializerFactory<Particles_t, Layout_t>;
    };


    struct MHD
    {
        auto static constexpr opts          = opts_;
        auto static constexpr field_options = MHDFieldOptions<opts>{};
        auto static constexpr mhd_options   = MHDOptions<field_options>{};
        using Layout_t                      = damn::core::PatchLayout<mhd_options>;
        using Resolver_t                    = UsingResolver<Layout_t, layout_mode, allocator_mode>;

        using Array_t = damn::core::NdArrayVector<dimension, field_value_type,
                                                  Resolver_t::c_ordering, allocator_mode>;

        using Grid_t           = Resolver_t::Grid_t;  // layout dependent
        using Field_t          = Resolver_t::Field_t; // layout dependent
        using VecField_t       = damn::core::VecField<Field_t, MHDQuantity>;
        using SymTensorField_t = damn::core::SymTensorField<Field_t, MHDQuantity>;
        using Electromag_t     = Electromag<VecField_t>;
    };
};

struct PLAMN_Sim_Types
{
    using SimFunctorParams = cppdict::Dict<int, unsigned int, double, std::size_t>;
    using SimFunctor       = std::function<void(SimFunctorParams const& /*params*/)>;
    using SimulationFunctors // code place id -> function_id -> function
        = std::unordered_map<std::string, std::unordered_map<std::string, SimFunctor>>;
};


} // namespace plamn::core


namespace plamn::strings
{

constexpr static std::string_view cma = ",";
}

#endif // PLAMN_CORE_INCLUDE_HPP
