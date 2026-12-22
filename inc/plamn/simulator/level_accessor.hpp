#ifndef PLAMN_SIMULATOR_LEVEL_ACCESSOR_HPP
#define PLAMN_SIMULATOR_LEVEL_ACCESSOR_HPP

// a level's patches as the level-wide particle movers take them: per patch its id (the key of
// the boxings), layout and args; electromag: the HybridPatch member pushed with (e.g. emAvg)

#include "damn/core/def.hpp"

#include <cstddef>
#include <string>
#include <tuple>
#include <vector>

namespace plamn::simulator
{
namespace detail
{
    // what a mover takes of a patch
    template<typename Patch>
    struct AccessorTypes
    {
        using Layout_t = Patch::Layout_t;
        struct Model_t
        {
            using particles_type  = Patch::Particles_t;
            using electromag_type = Patch::Electromag_t;
        };

        struct View
        {
            std::string id;
            Layout_t layout;
            std::tuple<typename Patch::Ions_t&, typename Patch::Electromag_t&> args;

            auto& patchID() const { return id; }
        };
    };
} // namespace detail

template<typename LevelData, typename Patch, auto electromag>
struct LevelAccessor
{
    using Layout_t = detail::AccessorTypes<Patch>::Layout_t;
    using Model_t  = detail::AccessorTypes<Patch>::Model_t;
    using View     = detail::AccessorTypes<Patch>::View;

    MKN_KUL_FN_SIG_RET std::size_t size() const { return only ? only->size() : data.data.size(); }

    View operator[](std::size_t const i)
    {
        auto& patch = *data.data[at(i)];
        return View{id(i), patch.layout, {patch.ions, patch.*electromag}};
    }

    MKN_KUL_FN_SIG_RET std::string id(std::size_t const i) const
    {
        return std::to_string(data.patches[at(i)].id);
    }

    // its i-th patch's index in the level
    MKN_KUL_FN_SIG_RET std::size_t at(std::size_t const i) const { return only ? (*only)[i] : i; }

    // every patch's domain moments zeroed at once (a depositor's domain deposit), per sets: a
    //  cluster's patches are whole sets (HybridLevel::cluster_of)
    void zero_moments()
    {
        if (!only)
            return Patch::zero_domain_moments(data.data);
        std::vector<Patch*> patches;
        for (auto const i : *only)
            patches.push_back(data.data[i].get());
        Patch::zero_domain_moments(patches);
    }

    LevelData& data;
    std::vector<std::size_t> const* only = nullptr; // a cluster's patches, none: the level's
};

// one patch as a mover takes a level's: for the movers whose caller threads the patches
//  (core::caller_threads_patches), a patch at a time
template<typename Patch, auto electromag>
struct PatchAccessor
{
    using Layout_t = detail::AccessorTypes<Patch>::Layout_t;
    using Model_t  = detail::AccessorTypes<Patch>::Model_t;
    using View     = detail::AccessorTypes<Patch>::View;

    MKN_KUL_FN_SIG_RET std::size_t size() const { return 1; }

    View operator[](std::size_t const /*i*/)
    {
        return View{"", patch.layout, {patch.ions, patch.*electromag}};
    }

    MKN_KUL_FN_SIG_RET std::string id(std::size_t const /*i*/) const { return ""; }

    Patch& patch;
};

} // namespace plamn::simulator

#endif // PLAMN_SIMULATOR_LEVEL_ACCESSOR_HPP
