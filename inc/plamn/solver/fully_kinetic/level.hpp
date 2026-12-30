#ifndef PLAMN_SOLVER_FULLY_KINETIC_LEVEL_HPP
#define PLAMN_SOLVER_FULLY_KINETIC_LEVEL_HPP

// what the fully kinetic model's advance uses of a level: its patches, its fields' ghost fills
//  and border sums, its particles' exchange (hierarchy/transfers.hpp)

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy
// IWYU pragma: no_forward_declare plamn::solver::Models

#include "plamn/amr/particle_access.hpp"

#include "plamn/hierarchy/transfers.hpp"

#include "plamn/solver/fully_kinetic/model.hpp"
#include "plamn/solver/models.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/copy_dao.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cstddef>
#include <string>

namespace plamn::solver::fully_kinetic
{
template<auto opts>
struct FKLevel
{
    static constexpr std::size_t dimension    = opts.dimension;
    static constexpr std::size_t interp_order = opts.interp_order;

    damn::amr::cartesian::Hierarchy<dimension>& hierarchy;
    Models<opts>& models;
    std::size_t ln;

    MKN_KUL_FN_SIG_RET std::size_t number() const { return ln; }
    MKN_KUL_FN_SIG_RET auto& data() { return models.fk.levels[static_cast<int>(ln)]; }
    MKN_KUL_FN_SIG_RET auto const& model() const { return models.fk; }

    // fn(patch) for every local patch
    void per_patch(auto&& fn)
    {
        for (auto& patch : data().data)
            fn(*patch);
    }
    // the patch ghosts of key's resources from the patches owning them
    void fill_ghosts(std::string const& key)
    {
        hierarchy::copy(hierarchy, models, ln, damn::amr::fill_ghosts, key);
    }
    // key's resources' patch ghost values added to the patches owning them
    void sum_borders(std::string const& key)
    {
        hierarchy::copy(hierarchy, models, ln, damn::amr::sum_borders, key);
    }
    // the particles a route copies (the leaving ones to the patches owning their cells)
    void copy(auto const how, amr::ParticleRoute auto const& copies)
    {
        hierarchy::copy(hierarchy, models, ln, how, copies);
    }
};

} // namespace plamn::solver::fully_kinetic

#endif // PLAMN_SOLVER_FULLY_KINETIC_LEVEL_HPP
