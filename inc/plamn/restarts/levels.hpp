#ifndef PLAMN_RESTARTS_LEVELS_HPP
#define PLAMN_RESTARTS_LEVELS_HPP

// a restart file's levels: each level's patches and what its model stores of them (/level<n>),
//  the boxes each level was clustered to (/clustered<n>): doc/restarts/restarts.md

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy
// IWYU pragma: no_forward_declare damn::core::Box

#include "plamn/models/hybrid/resources.hpp"

#include "plamn/solver/fully_kinetic/restarts.hpp"
#include "plamn/solver/hybrid/restarts.hpp"
#include "plamn/solver/mhd/restarts.hpp"
#include "plamn/solver/models.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/leases.hpp"
#include "damn/amr/untiled.hpp"
#include "damn/core/geometry/box.hpp" // IWYU pragma: keep (Box: the others forward declare it)
#include "damn/hdf5/damn_hdf5.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#if DAMN_HAS_HIGHFIVE
#include "damn/hdf5/checkpoint.hpp"
#include "damn/hdf5/level_table.hpp"
#endif

#include <cstddef>
#include <format>
#include <string>
#include <type_traits>
#include <vector>

namespace plamn::restarts
{
// the resources a restart stores of a level of the model's
MKN_KUL_FN_SIG_RET auto names(auto const& model);

#if DAMN_HAS_HIGHFIVE
// every level by its model, around the writing (the particle models' restart_writing: hybrid's on
//  hybrid_level(ln)), then the clustered boxes
template<auto opts>
void write_levels(damn::hdf5::h5::HighFiveFile& file,
                  damn::amr::cartesian::Hierarchy<opts.dimension>& h, solver::Models<opts>& models,
                  auto&& hybrid_level,
                  std::vector<std::vector<damn::core::Box<int, opts.dimension>>> const& clustered);
// levels [0, n_levels) into the hierarchy: each set, allocate(ln) (its patch data, linked),
//  then read; then the clustered boxes (n_clustered levels)
template<auto opts>
void read_levels(damn::hdf5::h5::HighFiveFile& file, int n_levels,
                 damn::amr::cartesian::Hierarchy<opts.dimension>& h, solver::Models<opts>& models,
                 auto&& allocate, int n_clustered,
                 std::vector<std::vector<damn::core::Box<int, opts.dimension>>>& clustered);
#endif



auto names(auto const& model)
{
    if constexpr (solver::is_mhd_model_v<std::remove_cvref_t<decltype(model)>>)
        return solver::mhd::restart_names(model);
    else if constexpr (solver::is_fk_model_v<std::remove_cvref_t<decltype(model)>>)
        return solver::fully_kinetic::restart_names(model);
    else
        return solver::hybrid::restart_names(model);
}

#if DAMN_HAS_HIGHFIVE
template<auto opts>
void write_levels(damn::hdf5::h5::HighFiveFile& file,
                  damn::amr::cartesian::Hierarchy<opts.dimension>& h, solver::Models<opts>& models,
                  auto&& hybrid_level,
                  std::vector<std::vector<damn::core::Box<int, opts.dimension>>> const& clustered)
{
    using namespace damn::hdf5;
    auto const particles_writing = [&](std::size_t const ln, bool const writing) {
        models.visit(ln, [&](auto& model) {
            using Model_t = std::remove_cvref_t<decltype(model)>;
            if constexpr (solver::is_hybrid_model_v<Model_t>)
                solver::hybrid::restart_writing(model, hybrid_level(ln), writing);
            else if constexpr (solver::is_fk_model_v<Model_t>)
                solver::fully_kinetic::restart_writing(model, model.levels[static_cast<int>(ln)],
                                                       writing);
        });
    };
    for (std::size_t ln = 0; ln < h.levels.size(); ++ln)
        particles_writing(ln, /*writing=*/true);
    for (std::size_t ln = 0; ln < h.levels.size(); ++ln)
        models.visit(ln, [&](auto& model) {
            auto& ld           = model.levels[static_cast<int>(ln)];
            auto const& stored = names(model);
            damn::amr::Leases leases;                       // tiled fields:
            leases.add(ld, stored, damn::amr::Lease::read); //  untiled to write
            models::with_restart_data(ld, models::RestartIO::write, [&](auto& data) {
                write_checkpoint(file, "/level" + std::to_string(ln), h.boxes.levels[ln], data,
                                 stored);
            });
        });
    for (std::size_t ln = 0; ln < clustered.size(); ++ln)
        write_boxes(file, "/clustered" + std::to_string(ln), clustered[ln]);
    for (std::size_t ln = 0; ln < h.levels.size(); ++ln)
        particles_writing(ln, /*writing=*/false);
}

template<auto opts>
void read_levels(damn::hdf5::h5::HighFiveFile& file, int const n_levels,
                 damn::amr::cartesian::Hierarchy<opts.dimension>& h, solver::Models<opts>& models,
                 auto&& allocate, int const n_clustered,
                 std::vector<std::vector<damn::core::Box<int, opts.dimension>>>& clustered)
{
    using namespace damn::hdf5;
    for (int ln = 0; ln < n_levels; ++ln)
    {
        auto const group = "/level" + std::to_string(ln);
        damn::amr::set_level(h.boxes, read_level<opts.dimension>(file, group + "/level", ln).level);
        allocate(ln);
        models.visit(static_cast<std::size_t>(ln), [&](auto& model) {
            auto& ld           = model.levels[ln];
            auto const& stored = names(model);
            damn::amr::Leases leases;                       // tiled fields: read
            leases.add(ld, stored, damn::amr::Lease::fill); //  untiled, written back
            models::with_restart_data(ld, models::RestartIO::read, [&](auto& data) {
                read_checkpoint(file, group, h.boxes.levels[ln], data, stored);
            });
        });
    }
    clustered.resize(static_cast<std::size_t>(n_clustered));
    for (std::size_t ln = 0; ln < clustered.size(); ++ln)
        clustered[ln] = read_boxes<opts.dimension>(file, "/clustered" + std::to_string(ln));
}
#endif

} // namespace plamn::restarts

#endif // PLAMN_RESTARTS_LEVELS_HPP
