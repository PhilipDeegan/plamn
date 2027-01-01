#ifndef PLAMN_HIERARCHY_HELD_COPY_HPP
#define PLAMN_HIERARCHY_HELD_COPY_HPP

// a level's copy held over a step's stages, a cluster at a time (damn::mpi::HeldCopy): a model's
//  resources by key, or a particle route's: doc/simulator/step_hooks.md#exchanges-per-cluster

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy
// IWYU pragma: no_forward_declare damn::mpi::Lane

#include "plamn/amr/particle_access.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/mpi/held_copy.hpp"
#include "damn/mpi/level_transfers.hpp"
#include "damn/mpi/outbox.hpp" // IWYU pragma: keep (Lane)

#include <cstddef>
#include <memory>
#include <string>

namespace plamn::hierarchy
{
// level ln's copy of key's resources, or of a particle route's, held on lane
template<std::size_t dim>
std::unique_ptr<damn::mpi::HeldCopy> held_copy(damn::amr::cartesian::Hierarchy<dim>& h,
                                               auto& models, std::size_t ln, auto how,
                                               std::string const& key, damn::mpi::Lane lane);
template<std::size_t dim, amr::ParticleRoute Copies>
std::unique_ptr<damn::mpi::HeldCopy> held_copy(damn::amr::cartesian::Hierarchy<dim>& h,
                                               auto& models, std::size_t ln, auto how,
                                               Copies const& copies, damn::mpi::Lane lane);



template<std::size_t dim>
std::unique_ptr<damn::mpi::HeldCopy> held_copy(damn::amr::cartesian::Hierarchy<dim>& h,
                                               auto& models, std::size_t const ln, auto const how,
                                               std::string const& key, damn::mpi::Lane const lane)
{
    std::unique_ptr<damn::mpi::HeldCopy> held;
    models.visit(ln, [&](auto& model) {
        auto& ld              = model.levels[static_cast<int>(ln)];
        auto const& resources = model.resources.at(key);
        held                  = damn::mpi::held_copy(
            h, ln, how, resources,
            damn::mpi::copy_access(model.field_access, ld, key, resources, how), ld, lane);
    });
    return held;
}

template<std::size_t dim, amr::ParticleRoute Copies>
std::unique_ptr<damn::mpi::HeldCopy> held_copy(damn::amr::cartesian::Hierarchy<dim>& h,
                                               auto& models, std::size_t const ln, auto const how,
                                               Copies const& copies, damn::mpi::Lane const lane)
{
    return damn::mpi::held_copy(h, ln, how, copies.pairs, copies.access,
                                models.hybrid.levels[static_cast<int>(ln)], lane);
}

} // namespace plamn::hierarchy

#endif // PLAMN_HIERARCHY_HELD_COPY_HPP
