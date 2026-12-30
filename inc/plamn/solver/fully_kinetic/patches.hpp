#ifndef PLAMN_SOLVER_FULLY_KINETIC_PATCHES_HPP
#define PLAMN_SOLVER_FULLY_KINETIC_PATCHES_HPP

// a fully kinetic level's patches, made with the cells around them other patches hold

#include "plamn/solver/fully_kinetic/model.hpp"

#include "damn/amr/hierarchy.hpp"
#include "damn/core/def.hpp"
#include "damn/core/geometry/box.hpp"

#include "mkn/kul/std/array.hpp"

#include <cstddef>
#include <memory>
#include <utility>

namespace plamn::input
{
struct Simulation;
} // namespace plamn::input

namespace plamn::solver::fully_kinetic
{
// a patch of level ln (its cells): the cells the level's other patches cover in its particle
//  ghost box (the movers' boxings)
template<auto opts, std::size_t dim>
MKN_KUL_FN_SIG_RET auto surroundings(FKModel<opts> const&, damn::amr::Hierarchy<dim> const& h,
                                     int const ln, damn::core::Box<int, dim> const& box);

template<auto opts>
MKN_KUL_FN_SIG_RET auto make_patch(FKModel<opts> const& model, auto const& layout,
                                   input::Simulation const& sim, auto const& surroundings,
                                   typename FKModel<opts>::Patch_t::Binding binding = {});



template<auto opts, std::size_t dim>
MKN_KUL_FN_SIG_RET auto surroundings(FKModel<opts> const&, damn::amr::Hierarchy<dim> const& h,
                                     int const ln, damn::core::Box<int, dim> const& box)
{
    using Patch_t      = FKModel<opts>::Patch_t;
    auto constexpr pgw = static_cast<int>(Patch_t::particle_ghost_width);
    using Surroundings = Patch_t::Surroundings;
    return Surroundings{damn::amr::covered_by_level(
        h, ln, damn::core::grow(box, mkn::kul::ConstArray<int, dim>(pgw)))};
}

template<auto opts>
MKN_KUL_FN_SIG_RET auto make_patch(FKModel<opts> const& model, auto const& layout,
                                   input::Simulation const& sim, auto const& surroundings,
                                   typename FKModel<opts>::Patch_t::Binding binding)
{
    using Patch_t = FKModel<opts>::Patch_t;
    return std::make_unique<Patch_t>(layout, sim, model.species, surroundings, std::move(binding));
}

} // namespace plamn::solver::fully_kinetic

#endif // PLAMN_SOLVER_FULLY_KINETIC_PATCHES_HPP
