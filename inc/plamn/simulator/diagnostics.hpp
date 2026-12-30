#ifndef PLAMN_SIMULATOR_DIAGNOSTICS_HPP
#define PLAMN_SIMULATOR_DIAGNOSTICS_HPP

// a Simulator's diagnostics, opt in: phareh5 or pharevtkhdf, a file per quantity; the formats, the
// ranks' order of writes, coupled hierarchies: doc/simulator/diagnostics.md
// phareh5: every rank creates every patch's datasets (collective), a rank with fewer passes empty

#include "plamn/core/numerics/primitive_conservative/primitive_conservative_transformer.hpp"

#include "plamn/models/hybrid/patch_view.hpp"

#include "plamn/diagnostic/phareh5.hpp"
#include "plamn/diagnostic/vtkhdf.hpp"

#include "plamn/solver/fully_kinetic/model.hpp"
#include "plamn/solver/hybrid/diagnostics.hpp"
#include "plamn/solver/mhd/model.hpp"
#include "plamn/solver/models.hpp"

#include "plamn/input/diagnostics.hpp"

#include "plamn/simulator/simulator.hpp"

#include "damn/amr/hierarchy.hpp"
#include "damn/comm/comm.hpp"
#include "damn/comm/reduce.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/vector.hpp"
#include "damn/hdf5/damn_hdf5.hpp"

#include "phlop/timing/scope.hpp"

#if DAMN_HAS_HIGHFIVE
#include "damn/hdf5/vtkhdf.hpp"
#endif

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

#ifndef PLAMN_DIAG_DOUBLES // diagnostics in double precision (PHARE_DIAG_DOUBLES)
#define PLAMN_DIAG_DOUBLES 0
#endif

namespace plamn::simulator
{
// the simulation's diagnostics (its dict's simulation/diagnostics) and their open files
struct Diagnostics
{
    using Float = std::conditional_t<PLAMN_DIAG_DOUBLES, double, float>;
    std::string dir;
    bool phareh5          = false; // else pharevtkhdf
    bool overwrite        = false; // pyphare's mode "overwrite": truncated at the first dump only
    int fine_dump_lvl_max = 0;     // levels 1 to it dumped at their substeps, 0: none
    std::vector<diagnostic::Diagnostic> list;
#if DAMN_HAS_HIGHFIVE
    std::map<std::string, std::unique_ptr<damn::hdf5::h5::HighFiveFile>> files; // open ones
#endif
    std::set<std::string> created;        // the files made (or truncated) so far
    damn::MinimizingVector<Float> buffer; // a level's rows on this rank
};

// before initialize: unknown quantities refused, the hybrid computed ones requested (their scratch
//  grids on every patch)
template<auto opts>
void setup_diagnostics(Simulator<opts>& sim, Diagnostics& diags);
// the diagnostics due at timestamp; whether any was
template<auto opts>
bool dump_diagnostics(Simulator<opts>& sim, Diagnostics& diags, double timestamp, double timestep);
// fine_dump_lvl_max: level ln alone at its substep's end (Simulator::on_substep_end)
template<auto opts>
void fine_dump(Simulator<opts>& sim, Diagnostics& diags, std::size_t ln, double time);
// the files flush_every left open, closed; the next dump reopens them
void flush_diagnostics(Diagnostics& diags);
// setup_diagnostics, fine dumps on sim's substeps: diags outlives sim's advances
template<auto opts>
void attach_diagnostics(Simulator<opts>& sim, Diagnostics& diags);
} // namespace plamn::simulator


namespace plamn::simulator::detail
{
template<auto opts>
void dump(Simulator<opts>& sim, Diagnostics& diags, diagnostic::Diagnostic& diag, double time,
          int only = -1); // the format's
// only >= 0: that level only, the others written empty
template<auto opts>
void dump_vtkhdf(Simulator<opts>& sim, Diagnostics& diags, diagnostic::Diagnostic& diag,
                 double time, int only = -1);
// only >= 0: that level only (the time holds that level)
template<auto opts>
void dump_phareh5(Simulator<opts>& sim, Diagnostics& diags, diagnostic::Diagnostic& diag,
                  double time, int only = -1);
} // namespace plamn::simulator::detail


namespace plamn::simulator
{
inline void flush_diagnostics([[maybe_unused]] Diagnostics& diags)
{
#if DAMN_HAS_HIGHFIVE
    diags.files.clear();
#endif
}

template<auto opts>
void attach_diagnostics(Simulator<opts>& sim, Diagnostics& diags)
{
    setup_diagnostics(sim, diags);
    sim.on_substep_end
        = [&sim, &diags](std::size_t const ln, double const t) { fine_dump(sim, diags, ln, t); };
}
} // namespace plamn::simulator


namespace plamn::simulator::detail
{
// whether the model's levels have the field quantity
template<typename Model>
    requires solver::is_mhd_model_v<Model>
bool provides(Model const& model, std::string const& quantity)
{
    return model.quantities.contains(quantity);
}
template<typename Model>
    requires solver::is_fk_model_v<Model>
bool provides(Model const& model, std::string const& quantity)
{
    return model.quantities.contains(quantity);
}
template<typename Model>
    requires solver::is_hybrid_model_v<Model>
bool provides(Model const& model, std::string const& quantity)
{
    return model.computed.contains(quantity) or model.quantities.contains(quantity);
}

// fn(the quantity's fields on a patch of the model's): MHD's V and P (and the bulk velocity,
//  its V) from the conservative state first; a hybrid computed quantity's
//  scratch grids (computed(patch, quantity): computed per level first), else the view's
template<typename Model>
    requires solver::is_mhd_model_v<Model>
void quantity_fields(Model const& model, auto& patch, std::string const& quantity, auto&&,
                     auto&& fn)
{
    if (quantity == "/mhd/V" or quantity == "/mhd/P" or quantity == "/ions/bulkVelocity")
    {
        auto& u = patch.states[0];
        core::PrimitiveConservativeTransformer{model.gamma}.to_primitive(
            patch.layout, u.rho, u.rhoV, u.B, u.Etot, u.V, u.P);
    }
    fn(diagnostic::quantity_for(model.quantities, quantity)(patch));
}
template<typename Model>
    requires solver::is_fk_model_v<Model>
void quantity_fields(Model const& model, auto& patch, std::string const& quantity, auto&&,
                     auto&& fn)
{
    fn(diagnostic::quantity_for(model.quantities, quantity)(patch));
}
template<typename Model>
    requires solver::is_hybrid_model_v<Model>
void quantity_fields(Model const& model, auto& patch, std::string const& quantity, auto&& computed,
                     auto&& fn)
{
    if (model.computed.contains(quantity))
        fn(computed(patch, quantity));
    else
        fn(diagnostic::quantity_for(model.quantities, quantity)(models::view(patch)));
}
} // namespace plamn::simulator::detail


namespace plamn::simulator
{
template<auto opts>
void setup_diagnostics(Simulator<opts>& sim, Diagnostics& diags)
{
    using Models_t = Simulator<opts>::Models_t;
    auto const& in = sim.input().diagnostics;
    input::check(in);
    diags.list = ::plamn::diagnostic::diagnostics_from(in); // a member is named diagnostic
    if (diags.list.empty())
        return;
    diags.phareh5 = in.format == input::DiagnosticFormat::phareh5;
    if constexpr (Models_t::fk_on) // whatever the format: not silently dropped
        for (auto const& d : diags.list)
            if (d.type == "particle")
                throw std::runtime_error("plamn diagnostics: fully kinetic particles to come: "
                                         + d.quantity);
    if (!diags.phareh5) // pharevtkhdf has no particles
        std::erase_if(diags.list, [](auto const& d) { return d.type == "particle"; });
    diags.dir               = in.dir;
    diags.overwrite         = in.overwrite;
    diags.fine_dump_lvl_max = in.fine_dump_lvl_max;
    if constexpr (Models_t::mhd_on)
        sim.models().mhd.quantities
            = diagnostic::mhd_quantities<typename solver::MHDModel<opts>::Patch_t>();
    if constexpr (Models_t::hybrid_on)
        sim.models().hybrid.quantities = solver::hybrid::diagnostic_quantities(sim.models().hybrid);
    if constexpr (Models_t::fk_on)
    {
        auto const names = [](auto const& pops) {
            std::vector<std::string> out;
            for (auto const& pop : pops)
                out.push_back(pop.name);
            return out;
        };
        auto const& species = sim.models().fk.species;
        sim.models().fk.quantities
            = diagnostic::fk_quantities<typename solver::FKModel<opts>::Patch_t>(
                names(species.ions), names(species.electrons));
    }
    // unknown quantities: at setup, not at a dump. A field on the levels of any model owning
    //  levels that provides it (none: quantity_for's error), particles on the hybrid levels
    bool constexpr mhd_on = Models_t::mhd_on, hybrid_on = Models_t::hybrid_on;
    bool const mhd_levels    = mhd_on and sim.models().mhd_levels > 0;
    bool const hybrid_levels = hybrid_on and sim.models().mhd_levels < sim.hierarchy().max_levels;
    for (auto const& d : diags.list)
    {
        if constexpr (Models_t::fk_on)
        {
            std::ignore = diagnostic::quantity_for(sim.models().fk.quantities, d.quantity);
            continue;
        }
        if (d.type == "particle")
        {
            if constexpr (hybrid_on)
                if (hybrid_levels)
                {
                    std::ignore
                        = solver::hybrid::particle_population(sim.models().hybrid, d.quantity);
                    continue;
                }
            throw std::runtime_error("plamn diagnostics: particles without hybrid levels: "
                                     + d.quantity);
        }
        bool provided = false;
        if constexpr (mhd_on)
            provided = provided or (mhd_levels and detail::provides(sim.models().mhd, d.quantity));
        if constexpr (hybrid_on)
            if (hybrid_levels and detail::provides(sim.models().hybrid, d.quantity))
            {
                provided = true;
                if (sim.is_computed(d.quantity)) // its scratch grids on every patch
                    sim.models().hybrid.requested.insert(d.quantity);
            }
        if (provided)
            continue;
        if constexpr (hybrid_on)
            if (hybrid_levels)
                std::ignore = diagnostic::quantity_for(sim.models().hybrid.quantities, d.quantity);
        if constexpr (mhd_on)
            std::ignore = diagnostic::quantity_for(sim.models().mhd.quantities, d.quantity);
    }
}

template<auto opts>
bool dump_diagnostics(Simulator<opts>& sim, Diagnostics& diags, double const timestamp,
                      double const timestep)
{
    bool dumped = false;
    for (auto& diag : diags.list)
        if (diagnostic::due(diag, timestamp, timestep))
        {
            detail::dump(sim, diags, diag, timestamp);
            dumped = true;
        }
    return dumped;
}

template<auto opts>
void fine_dump(Simulator<opts>& sim, Diagnostics& diags, std::size_t const ln, double const time)
{
    if (static_cast<int>(ln) > diags.fine_dump_lvl_max)
        return;
    for (auto& diag : diags.list)
        detail::dump(sim, diags, diag, time, static_cast<int>(ln));
}

template<auto opts>
void detail::dump(Simulator<opts>& sim, Diagnostics& diags, diagnostic::Diagnostic& diag,
                  double const time, int const only)
{
    if (diags.phareh5)
        detail::dump_phareh5(sim, diags, diag, time, only);
    else
        detail::dump_vtkhdf(sim, diags, diag, time, only);
}

template<auto opts>
void detail::dump_vtkhdf(Simulator<opts>& sim, Diagnostics& diags, diagnostic::Diagnostic& diag,
                         double const time, int const only)
{
    using Sim_t                               = Simulator<opts>;
    using Models_t                            = Sim_t::Models_t;
    std::size_t static constexpr dimension    = Sim_t::dimension;
    std::size_t static constexpr interp_order = Sim_t::interp_order;
    DAMN_LOG_SCOPE(1, "simulator::dump_vtkhdf");
#if DAMN_HAS_HIGHFIVE
    using namespace damn::hdf5;
    using Float = Diagnostics::Float;

    // fn(the quantity's fields on a patch of the model's)
    auto const computed_
        = [&](auto& patch, std::string const& q) { return sim.computed(patch, q); };
    auto const with_fields = [&](auto& model, auto& patch, auto&& fn) {
        detail::quantity_fields(model, patch, diag.quantity, computed_, fn);
    };
    auto const path        = diags.dir + "/" + diagnostic::file_name(diag.quantity);
    auto const max_levels  = sim.hierarchy().max_levels;
    std::size_t components = 0;
    {
        // the number of components, from any patch of a level providing it (a rank may have none)
        std::size_t local = 0;
        for (std::size_t ln = 0; ln < sim.n_levels() and local == 0; ++ln)
            sim.models().visit(ln, [&](auto& model) {
                auto const& ld = model.levels[static_cast<int>(ln)];
                if (!ld.data.empty() and detail::provides(model, diag.quantity))
                    with_fields(model, *ld.data[0], [&](auto const& f) { local = f.size(); });
            });
        components = damn::comm::max(local);
    }

    auto& file = diags.files[path];
    if (!file)
    {
        bool const truncate = diags.overwrite and !diags.created.count(path);
        if (sim.rank() == 0)
            std::filesystem::create_directories(diags.dir);
        damn::comm::barrier();
        file = std::make_unique<h5::HighFiveFile>(
            path, truncate ? h5::HiFile::Create | h5::HiFile::Truncate : h5::HiFile::OpenOrCreate);
        diags.created.insert(path);

        // the root attributes pyphare reads
        file->write_attribute("/", "dimension", static_cast<std::uint64_t>(dimension));
        file->write_attribute("/", "interpOrder", static_cast<std::uint64_t>(interp_order));
        std::vector<int> upper, periodic;
        for (std::size_t i = 0; i < dimension; ++i)
        {
            upper.push_back(sim.hierarchy().domain.upper[i]);
            periodic.push_back(sim.hierarchy().periodic[i]);
        }
        file->write_attribute("/", "domain_box", upper);
        file->write_attribute("/", "periodicities", periodic);
        if constexpr (Models_t::hybrid_on)
        {
            auto const& ions = sim.input().ions;
            for (std::size_t i = 0; i < sim.models().hybrid.population_names.size(); ++i)
                if (diag.quantity.starts_with("/ions/pop/" + sim.models().hybrid.population_names[i]
                                              + "/"))
                {
                    auto const& pop = ions[i];
                    file->write_attribute("/", "pop_mass", pop.mass);
                    file->write_attribute("/", "pop_charge", pop.charge);
                }
        }

        std::array<double, dimension> spacing{};
        for (std::size_t i = 0; i < dimension; ++i)
            spacing[i] = sim.hierarchy().dx[i];
        vtkhdf::init<Float>(*file, components, max_levels, spacing);
    }

    vtkhdf::append_step<Float>(*file, time);
    auto const empty_level = [&](int const ln) {
        damn::amr::Level<dimension> const none{ln, {}};
        vtkhdf::append_level<Float>(*file, ln, none, sim.rank(), components,
                                    std::span<Float const>());
    };
    for (int ln = 0; ln < max_levels; ++ln)
    {
        if (static_cast<std::size_t>(ln) >= sim.n_levels() or (only >= 0 and ln != only))
        {
            empty_level(ln);
            continue;
        }
        sim.models().visit(static_cast<std::size_t>(ln), [&](auto& model) {
            using Model_t = std::remove_cvref_t<decltype(model)>;
            if (!detail::provides(model, diag.quantity))
                return empty_level(ln); // not on this model's levels: as a level not there
            if constexpr (solver::is_hybrid_model_v<Model_t>)
                if (sim.is_computed(diag.quantity))
                    sim.compute(static_cast<std::size_t>(ln), diag.quantity);
            auto constexpr gw = Model_t::Patch_t::field_ghost_width;
            auto& ld          = model.levels[ln];

            // this rank's patches' rows, one after another
            std::vector<std::size_t> first{0};
            for (auto const& p : ld.patches)
                first.push_back(first.back() + vtkhdf::rows_of(p.box) * components);
            auto& buffer = diags.buffer.get(first.back());
            {
                DAMN_LOG_SCOPE(1, "simulator::dump_vtkhdf::convert");
                damn::core::ThreadPool::INSTANCE().patch_exec(
                    ld.data.size(), [&](auto const i) { return i; },
                    [&](auto const i) {
                        std::span<Float> rows{buffer.data() + first[i], first[i + 1] - first[i]};
                        with_fields(model, *ld.data[i], [&](auto const& grids) {
                            for (std::size_t c = 0; c < grids.size(); ++c)
                                diagnostic::primal_into<gw>(*grids[c], ld.patches[i].box, rows,
                                                            components, c);
                        });
                    });
            }
            DAMN_LOG_SCOPE(1, "simulator::dump_vtkhdf::write");
            vtkhdf::append_level<Float>(*file, ln, sim.hierarchy().levels[ln], sim.rank(),
                                        components,
                                        std::span<Float const>{buffer.data(), first.back()});
        });
    }

    // flush_every: closed every flush_every dumps (0: never), reopened at the next
    if (++diag.dumps; diag.flush_every != 0 and diag.dumps % diag.flush_every == 0)
        diags.files.erase(path);
#else
    throw std::runtime_error("plamn diagnostics: pharevtkhdf needs HDF5 (damn_hdf5): "
                             + diag.quantity + " at " + std::to_string(time));
#endif
}

template<auto opts>
void detail::dump_phareh5(Simulator<opts>& sim, Diagnostics& diags, diagnostic::Diagnostic& diag,
                          double const time, int const only)
{
    using Sim_t                               = Simulator<opts>;
    using Models_t                            = Sim_t::Models_t;
    std::size_t static constexpr dimension    = Sim_t::dimension;
    std::size_t static constexpr interp_order = Sim_t::interp_order;
    DAMN_LOG_SCOPE(1, "simulator::dump_phareh5");
#if DAMN_HAS_HIGHFIVE
    using namespace damn::hdf5;
    namespace ph5 = diagnostic::phareh5;
    using Float   = Diagnostics::Float;

    bool const particles = diag.type == "particle";
    // fn(the quantity's fields on a patch of the model's)
    auto const computed_
        = [&](auto& patch, std::string const& q) { return sim.computed(patch, q); };
    auto const with_fields = [&](auto& model, auto& patch, auto&& fn) {
        detail::quantity_fields(model, patch, diag.quantity, computed_, fn);
    };
    // datasets: the quantity's last path element, then _x.. (vectors), _xx.. (tensors)
    auto const name           = diag.quantity.substr(diag.quantity.rfind('/') + 1);
    auto const component_name = [&](std::size_t const c, std::size_t const n) {
        std::array<char const*, 3> constexpr vec{"_x", "_y", "_z"};
        std::array<char const*, 6> constexpr tensor{"_xx", "_xy", "_xz", "_yy", "_yz", "_zz"};
        return n == 1 ? name : name + (n == 3 ? vec.at(c) : tensor.at(c));
    };

    auto const path = diags.dir + "/" + ph5::file_name(diag.quantity);
    auto& file      = diags.files[path];
    if (!file)
    {
        bool const truncate = diags.overwrite and !diags.created.count(path);
        if (sim.rank() == 0)
            std::filesystem::create_directories(diags.dir);
        damn::comm::barrier();
        file = std::make_unique<h5::HighFiveFile>(
            path, truncate ? h5::HiFile::Create | h5::HiFile::Truncate : h5::HiFile::OpenOrCreate);
        diags.created.insert(path);
    }

    auto const time_key = ph5::time_key(time);
    int const first     = only >= 0 ? only : 0;
    int const last      = only >= 0 ? only : static_cast<int>(sim.n_levels()) - 1;
    for (int ln = first; ln <= last and static_cast<std::size_t>(ln) < sim.n_levels(); ++ln)
    {
        sim.models().visit(static_cast<std::size_t>(ln), [&](auto& model) {
            using Model_t = std::remove_cvref_t<decltype(model)>;
            using Patch_t = Model_t::Patch_t;
            if (!particles and !detail::provides(model, diag.quantity))
                return; // not on this model's levels: nothing, as a level not there
            // the fields' points written: the phareh5 ghost box (hybrid: per interp order; MHD: the
            //  patch's)
            auto constexpr gw = Patch_t::field_ghost_width;
            auto constexpr G  = [] {
                if constexpr (solver::is_mhd_model_v<Model_t>)
                    return std::uint32_t{gw};
                else
                    return ph5::field_ghosts<interp_order>;
            }();
            if constexpr (solver::is_hybrid_model_v<Model_t>)
                if (!particles and sim.is_computed(diag.quantity))
                    sim.compute(static_cast<std::size_t>(ln), diag.quantity);
            auto& ld            = model.levels[ln];
            auto const n_local  = ld.data.size();
            auto const n_slots  = damn::comm::max(n_local);
            auto const patch_at = [&](std::size_t const i) {
                auto const& p = ld.patches[i];
                return ph5::patch_path(time_key, ln, p.rank, p.id);
            };

            if (particles)
            {
                if constexpr (solver::is_hybrid_model_v<Model_t>)
                {
                    auto const pop = solver::hybrid::particle_population(model, diag.quantity);
                    bool const level_ghost = diag.quantity.ends_with("/levelGhost");
                    std::vector<ph5::ParticleColumns<dimension>> columns;
                    for (std::size_t i = 0; i < n_local; ++i)
                    {
                        auto const& p = ld.data[i]->ions[pop];
                        columns.push_back(ph5::particle_columns(
                            level_ghost ? p.levelGhostParticles() : p.domainParticles()));
                    }
                    using Shape = std::vector<std::size_t>;
                    for (std::size_t i = 0; i < n_slots; ++i)
                    {
                        bool const mine     = i < n_local;
                        std::size_t const n = mine ? columns[i].n : 0;
                        auto const at       = mine ? patch_at(i) + "/" : std::string{};
                        auto const shape
                            = [&](std::size_t const cols) { return n ? Shape{n, cols} : Shape{0}; };
                        file->template create_data_set_per_mpi<double>(n ? at + "weight" : "",
                                                                       shape(1));
                        file->template create_data_set_per_mpi<int>(n ? at + "iCell" : "",
                                                                    shape(dimension));
                        file->template create_data_set_per_mpi<double>(n ? at + "delta" : "",
                                                                       shape(dimension));
                        file->template create_data_set_per_mpi<double>(n ? at + "v" : "", shape(3));
                        file->write_attributes_per_mpi(
                            mine ? patch_at(i) : "", "ghosts",
                            std::size_t{ph5::particle_ghosts<interp_order>});
                    }
                    for (std::size_t i = 0; i < n_local; ++i)
                        if (auto const& c = columns[i]; c.n)
                        {
                            auto const at = patch_at(i) + "/";
                            file->write_data_set_flat(at + "weight", c.weight.data());
                            file->write_data_set_flat(at + "iCell", c.iCell.data());
                            file->write_data_set_flat(at + "delta", c.delta.data());
                            file->write_data_set_flat(at + "v", c.v.data());
                        }
                }
            }
            else
            {
                // every component of every local patch, its shape and values
                std::size_t components = 0;
                for (std::size_t i = 0; i < n_local and components == 0; ++i)
                    with_fields(model, *ld.data[i], [&](auto const& f) { components = f.size(); });
                components = damn::comm::max(components);
                std::vector<std::vector<std::vector<std::size_t>>> shapes(n_local);
                std::vector<std::vector<std::vector<Float>>> values(n_local);
                for (std::size_t i = 0; i < n_local; ++i)
                    with_fields(model, *ld.data[i], [&](auto const& grids) {
                        shapes[i].resize(grids.size());
                        values[i].resize(grids.size());
                        for (std::size_t c = 0; c < grids.size(); ++c)
                            ph5::field_values<gw, G>(*grids[c], ld.patches[i].box, shapes[i][c],
                                                     values[i][c]);
                    });
                for (std::size_t i = 0; i < n_slots; ++i)
                    for (std::size_t c = 0; c < components; ++c)
                    {
                        bool const mine = i < n_local;
                        auto const at   = mine ? patch_at(i) + "/" + component_name(c, components)
                                               : std::string{};
                        file->template create_data_set_per_mpi<Float>(
                            at, mine ? shapes[i][c] : std::vector<std::size_t>(dimension, 0));
                        file->write_attributes_per_mpi(at, "ghosts", std::size_t{G});
                    }
                for (std::size_t i = 0; i < n_local; ++i)
                    for (std::size_t c = 0; c < components; ++c)
                        file->write_data_set_flat(patch_at(i) + "/" + component_name(c, components),
                                                  values[i][c].data());
            }

            // the patches' attributes
            for (std::size_t i = 0; i < n_slots; ++i)
            {
                bool const mine = i < n_local;
                auto const at   = mine ? patch_at(i) : std::string{};
                std::vector<int> lower(dimension), upper(dimension);
                std::vector<std::uint32_t> cells(dimension);
                std::vector<double> origin(dimension);
                if (mine)
                {
                    auto const& layout = ld.data[i]->layout;
                    for (std::size_t d = 0; d < dimension; ++d)
                    {
                        lower[d]  = layout.cells.lower[d];
                        upper[d]  = layout.cells.upper[d];
                        cells[d]  = static_cast<std::uint32_t>(upper[d] - lower[d] + 1);
                        origin[d] = layout.origin[d];
                    }
                }
                file->write_attributes_per_mpi(at, "origin", origin);
                file->write_attributes_per_mpi(at, "nbrCells", cells);
                file->write_attributes_per_mpi(at, "lower", lower);
                file->write_attributes_per_mpi(at, "upper", upper);
                file->write_attributes_per_mpi(at, "mpi_rank",
                                               static_cast<std::size_t>(sim.rank()));
            }
        });
    }

    // the file's attributes (the simulation's, the population's, the diagnostic's)
    std::vector<int> domain_upper, periodic;
    std::vector<double> cell_width, origin(dimension, 0.);
    for (std::size_t i = 0; i < dimension; ++i)
    {
        domain_upper.push_back(sim.hierarchy().domain.upper[i]);
        periodic.push_back(sim.hierarchy().periodic[i]);
        cell_width.push_back(sim.hierarchy().dx[i]);
    }
    file->write_attribute("/", "dimension", static_cast<std::size_t>(dimension));
    file->write_attribute("/", "interpOrder", static_cast<std::size_t>(interp_order));
    file->write_attribute("/", "layoutType", std::string{"yee"});
    file->write_attribute("/", "domain_box", domain_upper);
    file->write_attribute("/", "cell_width", cell_width);
    file->write_attribute("/", "origin", origin);
    file->write_attribute("/", "periodicities", periodic);
    if constexpr (Models_t::hybrid_on)
    {
        auto const& ions = sim.input().ions;
        for (std::size_t i = 0; i < sim.models().hybrid.population_names.size(); ++i)
            if (diag.quantity.starts_with("/ions/pop/" + sim.models().hybrid.population_names[i]
                                          + "/"))
            {
                auto const& pop = ions[i];
                file->write_attribute("/", "pop_mass", pop.mass);
                file->write_attribute("/", "pop_charge", pop.charge);
            }
    }
    for (auto const& [key, value] : diag.attributes)
        std::visit([&](auto const& v) { file->write_attribute("/py_attrs", key, v); }, value);

    // flush_every: closed every flush_every dumps (0: never), reopened at the next
    if (++diag.dumps; diag.flush_every != 0 and diag.dumps % diag.flush_every == 0)
        diags.files.erase(path);
#else
    throw std::runtime_error("plamn diagnostics: phareh5 needs HDF5 (damn_hdf5): " + diag.quantity
                             + " at " + std::to_string(time));
#endif
}
} // namespace plamn::simulator

#endif // PLAMN_SIMULATOR_DIAGNOSTICS_HPP
