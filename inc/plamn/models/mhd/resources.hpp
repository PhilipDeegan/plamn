#ifndef PLAMN_MODELS_MHD_RESOURCES_HPP
#define PLAMN_MODELS_MHD_RESOURCES_HPP

// an MHD patch's resources as damn's schedules see them, by name, in a fixed order: the same on
//  every patch of the model (grid_table): doc/models/mhd/patch.md

#include "plamn/amr/resources.hpp"

#include "plamn/models/mhd/patch.hpp"

#include "damn/amr/untiled.hpp"

#include <cstddef>
#include <memory>
#include <string>

namespace plamn::models
{
// fn(name, grid) for each field grid damn's schedules may move, by its name
template<auto opts>
void for_each_field_grid(MHDPatch<opts>& patch, auto&& fn)
{
    auto const scalar = [&](auto& grid) { fn(grid.name(), grid); };
    auto const vector = [&](auto& v) {
        for (auto& g : v.grids)
            scalar(g);
    };
    for (auto& u : patch.states.data)
    {
        scalar(u->rho);
        vector(u->rhoV);
        vector(u->B);
        scalar(u->Etot);
        vector(u->V);
        scalar(u->P);
    }
    scalar(patch.old.rho);
    vector(patch.old.rhoV);
    vector(patch.old.B);
    scalar(patch.old.Etot);
    vector(patch.E);
    for (std::size_t d = 0; d < MHDPatch<opts>::dimension; ++d)
        for (auto* f : {&patch.butcher[d], &patch.flux_sum[d]})
        {
            scalar(f->F_rho);
            vector(f->F_rhoV);
            scalar(f->F_Etot);
        }
    vector(patch.butcherE);
    vector(patch.flux_sum_E);
    for (auto* v : {&patch.external_B, &patch.external_dBdt}) // every patch or none: the input's
        if (*v)
            vector(**v);
    for_each_coupling_vector(patch, vector); // last: the other patches' indices unchanged
}

// MHD patches have no scratch grids: every one is fixed (grid_table)
template<auto opts>
void for_each_fixed_field_grid(MHDPatch<opts>& patch, auto&& fn)
{
    for_each_field_grid(patch, fn);
}

template<auto opts>
void for_each_resource(MHDPatch<opts>& patch, auto&& fn)
{
    using Patch   = MHDPatch<opts>;
    auto const gw = Patch::field_ghost_width;
    for_each_field_grid(patch, [&](std::string const& name, auto& grid) {
        damn::amr::field_resource_for<gw>(patch.untiled, name, grid, fn);
    });
}

// LevelData holds patches by unique_ptr
template<auto opts>
void for_each_resource(std::unique_ptr<MHDPatch<opts>>& patch, auto&& fn)
{
    for_each_resource(*patch, fn);
}

} // namespace plamn::models

#endif // PLAMN_MODELS_MHD_RESOURCES_HPP
