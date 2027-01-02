#ifndef PLAMN_MODELS_HYBRID_SETS_HPP
#define PLAMN_MODELS_HYBRID_SETS_HPP

// a hybrid level's scalar fields in sets, by what a regrid does with them:
//  doc/models/level_sets.md

#include "plamn/core/data/electrons/closures.hpp"
#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"

#include "plamn/models/external_field_set.hpp"

#include "damn/amr/set_spec.hpp"
#include "damn/core/data/grid/tensorfield.hpp"
#include "damn/core/overloads.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <array>
#include <cstddef>
#include <ranges>
#include <string>
#include <variant>
#include <vector>

namespace plamn::models::hybrid
{
using Scalar  = core::HybridQuantity::Scalar;
using HybridQ = core::HybridQuantity;
using Set     = damn::amr::SetSpec<Scalar>;

// a coarser MHD level's primitives refined over the hybrid level above it, cell centred (coupling)
inline constexpr std::array<char const*, 5> mhd_prim_names{"mhd_rho", "mhd_V_x", "mhd_V_y",
                                                           "mhd_V_z", "mhd_P"};
// and the density and velocity at the coarser step's start, for the level ghost moments between
//  its start and end (solver/hybrid/mhd_moment_ghosts.hpp)
inline constexpr std::array<char const*, 4> mhd_prim_old_names{"mhd_rho_old", "mhd_V_x_old",
                                                               "mhd_V_y_old", "mhd_V_z_old"};

// the hybrid level's conserved state for the MHD level under it, cell centred (the coupling's
//  sync, only if its spec has one): filled and coarsened at the coarser step's end
inline constexpr std::array<char const*, 5> mhd_sync_names{"sync_rho", "sync_rhoV_x", "sync_rhoV_y",
                                                           "sync_rhoV_z", "sync_Etot"};

// the hybrid level's flux sums over a coarser step along direction d, on d's faces (B_d's
//  centring, MHD's fluxes'): rho, rho V x y z, Etot (the coupling's reflux, only if its spec has
//  one)
inline constexpr std::array<std::array<char const*, 5>, 3> mhd_reflux_names_by_direction{{
    {"reflux_F_rho_x", "reflux_F_rhoV_x_x", "reflux_F_rhoV_x_y", "reflux_F_rhoV_x_z",
     "reflux_F_Etot_x"},
    {"reflux_F_rho_y", "reflux_F_rhoV_y_x", "reflux_F_rhoV_y_y", "reflux_F_rhoV_y_z",
     "reflux_F_Etot_y"},
    {"reflux_F_rho_z", "reflux_F_rhoV_z_x", "reflux_F_rhoV_z_y", "reflux_F_rhoV_z_z",
     "reflux_F_Etot_z"},
}};
MKN_KUL_FN_SIG_RET inline auto const& mhd_reflux_names(std::size_t const d)
{
    return mhd_reflux_names_by_direction[d];
}
MKN_KUL_FN_SIG_RET inline Scalar mhd_reflux_qty(std::size_t const d)
{
    return std::array{Scalar::Bx, Scalar::By, Scalar::Bz}[d];
}

// a population's resource names, its moments' (sets') and its particle arrays', made once per
//  patch: a walk of the patch's resources gives them without building any
struct PopulationNames
{
    explicit PopulationNames(std::string const& pop)
        : density{pop + "_density"}
        , charge_density{pop + "_charge_density"}
        , flux{pop + "_flux_x", pop + "_flux_y", pop + "_flux_z"}
    {
        for (std::size_t i = 0; i < core::particle_array_kinds; ++i)
            particles[i] = pop + "_" + core::particle_array_names[i];
    }

    std::string density, charge_density;
    std::array<std::string, 3> flux;
    std::array<std::string, core::particle_array_kinds> particles; // by core::ParticleArray
};

// the sets of a hybrid model's patches: the populations' names, the electrons' closure, the
//  input's external field; over_mhd: the level over an MHD level, sync: and its feedback syncs,
//  reflux_directions: and refluxes, its flux sums' directions (the dimension; 0: no reflux);
//  resistive: the ions pushed with their own E (E - eta J: core/numerics/ion_friction)
MKN_KUL_FN_SIG_RET inline std::vector<Set>
sets(std::vector<std::string> const& populations, core::hybrid::ElectronClosure const& closure,
     ExternalFieldSet const external = {}, bool const over_mhd = false, bool const sync = false,
     std::size_t const reflux_directions = 0, bool const resistive = false)
{
    std::vector<Set> out;

    // the state a step starts from
    out.push_back(Set{"em", damn::amr::OnRegrid::move}
                      .vector("EM_B", HybridQ::B())
                      .vector("EM_E", HybridQ::E()));

    // a step's own: predictor, average, J; the step's start (prepare_step, after a regrid too)
    out.push_back(Set{"em_step", damn::amr::OnRegrid::remap}
                      .vector("EMPred_B", HybridQ::B())
                      .vector("EMPred_E", HybridQ::E())
                      .vector("EMAvg_B", HybridQ::B())
                      .vector("EMAvg_E", HybridQ::E())
                      .vector("J", HybridQ::J())
                      .vector("EM_B_old", HybridQ::B())
                      .vector("EM_E_old", HybridQ::E())
                      .scalar("ions_charge_density_old", Scalar::rho)
                      .vector("ions_charge_flux_old", HybridQ::V()));

    // the ions' E under resistivity: set before each push (without: they are pushed with EMAvg_E)
    if (resistive)
        out.push_back(Set{"ion_push", damn::amr::OnRegrid::remap}.vector("EMIons_E", HybridQ::E()));

    // E summed over a coarser step's substeps for the reflux: moved until shown otherwise
    out.push_back(Set{"flux_sum", damn::amr::OnRegrid::move}.vector("EM_fluxSum_E", HybridQ::E()));

    // the ion totals: deposited and coarsened again after a regrid (rebuild_moments_)
    out.push_back(Set{"ion_moments", damn::amr::OnRegrid::remap}
                      .scalar("ions_charge_density", Scalar::rho)
                      .scalar("ions_mass_density", Scalar::rho)
                      .vector("ions_bulk_velocity", HybridQ::V())
                      .vector("ions_charge_flux", HybridQ::V()));

    // each population's moments: deposited again from its particles (refined_moments)
    for (auto const& pop : populations)
        out.push_back(Set{"pop_" + pop, damn::amr::OnRegrid::remap}
                          .scalar(pop + "_density", Scalar::rho)
                          .scalar(pop + "_charge_density", Scalar::rho)
                          .vector(pop + "_flux", HybridQ::V()));

    // the electrons: Ve from the ions and J each step; Pe the closure's state when its next step
    //  reads it first (electron_restart_names), else set each step
    auto const state = core::hybrid::electron_restart_names(closure);
    auto const moved
        = [&](std::string const& name) { return std::ranges::find(state, name) != state.end(); };
    out.push_back(Set{"electrons", damn::amr::OnRegrid::remap}.vector("Ve", HybridQ::V()));
    out.push_back(
        Set{"Pe", moved("Pe") ? damn::amr::OnRegrid::move : damn::amr::OnRegrid::remap}.scalar(
            "Pe", Scalar::P));

    // the closure's own fields (electron_fields: polytropic Se_old, Se, Se_tmp): from Pe each
    //  step, remapped
    if (auto const fields = core::hybrid::electron_fields(closure); !fields.empty())
    {
        Set set{"electron_closure", damn::amr::OnRegrid::remap};
        for (auto const& field : fields)
            std::visit(damn::core::overloads{
                           [&](core::hybrid::ScalarFieldDescriptor const& d) {
                               set.scalar(d.name, d.qty);
                           },
                           [&](core::hybrid::VectorFieldDescriptor const& d) {
                               set.vector(d.name, core::componentsQuantities(d.qty));
                           },
                           [&](core::hybrid::TensorFieldDescriptor const& d) {
                               auto const names = damn::core::detail::tensor_field_names<2>(d.name);
                               auto const qtys  = core::componentsQuantities(d.qty);
                               for (std::size_t c = 0; c < names.size(); ++c)
                                   set.scalar(names[c], qtys[c]);
                           }},
                       field);
        out.push_back(set);
    }

    add_external_field(out, external, HybridQ::B());
    // the coupling's: MHD's primitives refined each coarser step, read by the spawns (remapped)
    if (over_mhd)
    {
        Set set{"hybrid_coupling", damn::amr::OnRegrid::remap};
        for (auto const* name : mhd_prim_names)
            set.scalar(name, Scalar::AllDual);
        for (auto const* name : mhd_prim_old_names)
            set.scalar(name, Scalar::AllDual);
        out.push_back(set);
    }
    if (over_mhd and sync) // refilled before each read: nothing to carry over a regrid
    {
        Set set{"hybrid_sync", damn::amr::OnRegrid::remap};
        for (auto const* name : mhd_sync_names)
            set.scalar(name, Scalar::AllDual);
        out.push_back(set);
    }
    if (over_mhd and reflux_directions > 0) // zeroed at each coarser step's start
    {
        Set set{"hybrid_reflux", damn::amr::OnRegrid::remap};
        for (std::size_t d = 0; d < reflux_directions; ++d)
            for (auto const& name : mhd_reflux_names(d))
                set.scalar(name, mhd_reflux_qty(d));
        out.push_back(set);
    }
    return out;
}

} // namespace plamn::models::hybrid

#endif // PLAMN_MODELS_HYBRID_SETS_HPP
