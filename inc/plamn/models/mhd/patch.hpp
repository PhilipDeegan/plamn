#ifndef PLAMN_MODELS_MHD_PATCH_HPP
#define PLAMN_MODELS_MHD_PATCH_HPP

// one patch of an MHD level, what the time integration schemes use; its fields over its slices of
// its level's sets (LevelSets); its members and the resources damn's schedules may move:
// doc/models/mhd/patch.md
// not movable: the vector fields are views over members

#include "damn/core/def.hpp"
#include "plamn/amr/untiled.hpp"
#include "plamn/core/data/field/level_fields.hpp"
#include "plamn/models/mhd/coupling_storage.hpp"
#include "plamn/models/mhd/sets.hpp"
#include "plamn/models/patch_storage.hpp"
#include "plamn/core/models/mhd_state.hpp"
#include "plamn/core/models/quantities/mhd_quantities.hpp"
#include "plamn/plamn_core.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>
#include <utility>
#include <format>

namespace plamn::models
{
template<auto opts>
struct MHDPatch
{
    using Types      = core::PLAMN_Types<opts>::MHD;
    using Layout_t   = Types::Layout_t;
    using Grid_t     = Types::Grid_t;
    using S          = core::MHDQuantity::Scalar;
    using V          = core::MHDQuantity::Vector;

    // its fields over its slices of the level's sets (models/patch_storage.hpp)
    using Storage    = PatchStorage<opts, Types, S>;
    using Storage_t  = Storage::Storage_t;
    using Sets_t     = Storage::Sets_t;
    using Binding    = Storage::Binding;
    using field_type = Storage_t; // what diagnostics read (diagnostic/quantities.hpp)

    auto static constexpr dimension         = Layout_t::dimension;
    auto static constexpr field_ghost_width = Layout_t::ghost_width;

    // a vector field view over its components' slices (name_x, name_y, name_z)
    struct VecField : Types::VecField_t
    {
        using Super = Types::VecField_t;

        VecField(MHDPatch& patch, std::string const& name, V const qty)
            : Super{name, qty}
            , grids{patch.store_(Super::componentNames()[0], component_qty_(0)),
                    patch.store_(Super::componentNames()[1], component_qty_(1)),
                    patch.store_(Super::componentNames()[2], component_qty_(2))}
        {
            for (std::size_t i = 0; i < 3; ++i)
                (*this)[i].setBuffer(&grids[i]);
        }
        VecField(VecField const&)            = delete;
        VecField(VecField&&)                 = delete;
        VecField& operator=(VecField const&) = delete;
        VecField& operator=(VecField&&)      = delete;

        std::array<Storage_t, 3> grids;

    private:
        MKN_KUL_FN_SIG_RET S component_qty_(std::size_t const i) const
        {
            return core::MHDQuantity::componentsQuantities(Super::physicalQuantity())[i];
        }
    };

    // a vector field view over its own grids (name_x, name_y, name_z): not in the sets
    struct OwnedVecField : Types::VecField_t
    {
        using Super = Types::VecField_t;

        OwnedVecField(std::string const& name, Layout_t const& layout, V const qty,
                      std::optional<double> const value = std::nullopt)
            : Super{name, qty}
            , grids{grid_(0, layout, value), grid_(1, layout, value), grid_(2, layout, value)}
        {
            Super::setBuffer(&grids);
        }
        OwnedVecField(OwnedVecField const&)            = delete;
        OwnedVecField(OwnedVecField&&)                 = delete;
        OwnedVecField& operator=(OwnedVecField const&) = delete;
        OwnedVecField& operator=(OwnedVecField&&)      = delete;

        std::array<Grid_t, 3> grids;

    private:
        Grid_t grid_(std::size_t const i, Layout_t const& layout,
                     std::optional<double> const value) const
        {
            return Grid_t{Super::componentNames()[i], layout,
                          core::MHDQuantity::componentsQuantities(Super::physicalQuantity())[i],
                          value};
        }
    };

    using State_t  = core::MHDState<Storage_t, VecField>;
    using Fluxes_t = core::MHDFaceFluxes<Storage_t, VecField>;
    using CT_t     = core::MHDFaceCT<Storage_t, VecField>;

    // Hall MHD (the build's opts.Hall): the faces' current and rho averages (jt, rhot) the
    //  constrained transport reads, per face direction; in no other build
    auto static constexpr hall = opts.Hall;
    struct HallCT
    {
        VecField jt;
        Storage_t rhot;
    };
    struct NoHall
    {
    };

    // states[s]: a scheme's states, made at the patch's making
    struct States
    {
        std::vector<std::unique_ptr<State_t>> data;

        MKN_KUL_FN_SIG_RET State_t& operator[](std::size_t const s) { return *data[s]; }
        MKN_KUL_FN_SIG_RET State_t const& operator[](std::size_t const s) const { return *data[s]; }
        MKN_KUL_FN_SIG_RET std::size_t size() const { return data.size(); }
    };

    // a state's names: pyphare's for the advanced one, _s<s> after the others'
    MKN_KUL_FN_SIG_RET static std::string state_name(std::string const& name, std::size_t const s)
    {
        return mhd::state_name(name, s);
    }

    // sets laid out on these patches' layouts (a level's local patches, in its order)
    static std::shared_ptr<Sets_t> make_sets(std::size_t const n_states,
                                             std::vector<Layout_t> const& layouts)
    {
        return Storage::make_sets(mhd::sets(n_states, hall), layouts);
    }

    // binding: where its fields are, in its level's sets; none: sets of its own (one patch)
    MHDPatch(Layout_t const& layout_, std::size_t const n_states, Binding binding = {})
        : layout{layout_}
        , binding_{binding.sets ? std::move(binding) : Binding{make_sets(n_states, {layout_}), 0}}
    {
        for (std::size_t s = 0; s < n_states; ++s)
            states.data.emplace_back(new State_t{
                store_(state_name("rho", s), S::rho),
                VecField{*this, state_name("rhoV", s), V::rhoV},
                VecField{*this, state_name("B", s), V::B}, store_(state_name("Etot", s), S::Etot),
                VecField{*this, state_name("V", s), V::V}, store_(state_name("P", s), S::P)});

        // the sets are not set when laid out: what starts at 0
        auto const zero = [](auto& grid) { grid.fill(0.); };
        for_each_step_grid_(zero);
        if constexpr (DAMN_DEBUG)
        {
            auto const nan
                = [](auto& grid) { grid.fill(std::numeric_limits<double>::quiet_NaN()); };
            for (auto& u : states.data)
                for_each_state_grid(*u, nan);
            for_each_state_grid(old, nan);
        }
    }

    MHDPatch(MHDPatch const&)            = delete;
    MHDPatch(MHDPatch&&)                 = delete;
    MHDPatch& operator=(MHDPatch const&) = delete;
    MHDPatch& operator=(MHDPatch&&)      = delete;

    // fn(grid) for every grid of a state
    static void for_each_state_grid(State_t& u, auto&& fn)
    {
        fn(u.rho);
        for (auto* v : {&u.rhoV, &u.B})
            for (auto& g : v->grids)
                fn(g);
        fn(u.Etot);
        for (auto& g : u.V.grids)
            fn(g);
        fn(u.P);
    }

    // fn(grid) for every grid of the patch
    void for_each_grid(auto&& fn)
    {
        auto const vector = [&](auto& v) { // VecField, OwnedVecField (the coupling's)
            for (auto& g : v.grids)
                fn(g);
        };
        for (auto& u : states.data)
            for_each_state_grid(*u, fn);
        for_each_state_grid(old, fn);
        vector(E);
        vector(butcherE);
        vector(flux_sum_E);
        vector(J);
        vector(E_diss);
        for (auto* faces : {&fluxes, &butcher, &flux_sum})
            for (auto& f : *faces)
            {
                fn(f.F_rho);
                vector(f.F_rhoV);
                fn(f.F_Etot);
            }
        for (auto& c : ct)
        {
            vector(c.vt);
            for (auto* g : {&c.aL, &c.aR, &c.dL, &c.dR})
                fn(*g);
        }
        if constexpr (hall)
            for (auto& h : hall_ct)
            {
                vector(h.jt);
                fn(h.rhot);
            }
        for_each_coupling_vector(*this, vector);
    }

    Layout_t layout;
    // where its fields are (the sets kept alive while it is)
    Binding binding_;

    // the set's field named name on this patch
    Storage_t store_(std::string const& name, S const qty)
    {
        return Storage::store(binding_, layout, name, name, qty);
    }

    States states;
    State_t old{store_("rho_old", S::rho),      VecField{*this, "rhoV_old", V::rhoV},
                VecField{*this, "B_old", V::B}, store_("Etot_old", S::Etot),
                VecField{*this, "V_old", V::V}, store_("P_old", S::P)};
    VecField E{*this, "E", V::E}, butcherE{*this, "butcherE", V::E};
    std::array<Fluxes_t, 3> fluxes{fluxes_("x", S::ScalarFlux_x, V::VecFlux_x),
                                   fluxes_("y", S::ScalarFlux_y, V::VecFlux_y),
                                   fluxes_("z", S::ScalarFlux_z, V::VecFlux_z)};
    std::array<Fluxes_t, 3> butcher{fluxes_("butcher_x", S::ScalarFlux_x, V::VecFlux_x),
                                    fluxes_("butcher_y", S::ScalarFlux_y, V::VecFlux_y),
                                    fluxes_("butcher_z", S::ScalarFlux_z, V::VecFlux_z)};
    std::array<CT_t, 3> ct{ct_("x", S::ScalarFlux_x, V::VecFlux_x),
                           ct_("y", S::ScalarFlux_y, V::VecFlux_y),
                           ct_("z", S::ScalarFlux_z, V::VecFlux_z)};
    std::array<Fluxes_t, 3> flux_sum{fluxes_("sum_x", S::ScalarFlux_x, V::VecFlux_x),
                                     fluxes_("sum_y", S::ScalarFlux_y, V::VecFlux_y),
                                     fluxes_("sum_z", S::ScalarFlux_z, V::VecFlux_z)};
    VecField flux_sum_E{*this, "E_sum", V::E};
    // resistive MHD (MHDSteps: eta > 0): J = curl B, the dissipative E = eta J; Hall: J too
    VecField J{*this, "J", V::J}, E_diss{*this, "E_diss", V::E};
    std::conditional_t<hall, std::array<HallCT, 3>, NoHall> hall_ct = hall_ct_();

    // under a hybrid level: E at the step's start, its E ghosts interpolate in time between it
    //  and E (simulator/coupling.hpp)
    struct UnderHybrid
    {
        explicit UnderHybrid(Layout_t const& layout)
            : E_old{"E_old", layout, V::E, 0.}
        {
        }
        OwnedVecField E_old; // on the boundary level's patches only: not in the sets
    };
    [[no_unique_address]] CouplingStorage<
        std::conditional_t<opts.hybrid_enabled, UnderHybrid, void>, void> coupling{};

    // a face's fluxes' grids: F_rho, F_rhoV (x y z), F_Etot
    static std::array<Storage_t*, 5> flux_grids(Fluxes_t& f)
    {
        auto& v = f.F_rhoV.grids; // Grid overloads operator&
        return {std::addressof(f.F_rho), std::addressof(v[0]), std::addressof(v[1]),
                std::addressof(v[2]), std::addressof(f.F_Etot)};
    }
    static void for_each_flux_grid(Fluxes_t& f, auto&& fn)
    {
        for (auto* g : flux_grids(f))
            fn(*g);
    }

    // tiled fields: their untiled temporaries while a whole patch operation (damn's schedules)
    //  works on them
    using Untiled_t = amr::UntiledFor_t<Grid_t>;
    Untiled_t untiled;
    // the grids for_each_field_grid moves, in its order (see grid_table)
    std::vector<Storage_t*> grid_table_;

private:
    Fluxes_t fluxes_(std::string const& d, S const sf, V const vf)
    {
        return Fluxes_t{store_("F_rho_" + d, sf), VecField{*this, "F_rhoV_" + d, vf},
                        store_("F_Etot_" + d, sf)};
    }
    auto hall_ct_()
    {
        if constexpr (hall)
        {
            auto const one = [&](std::string const& d, S const sf, V const vf) {
                return HallCT{VecField{*this, "ct_jt_" + d, vf}, store_("ct_rhot_" + d, sf)};
            };
            return std::array{one("x", S::ScalarFlux_x, V::VecFlux_x),
                              one("y", S::ScalarFlux_y, V::VecFlux_y),
                              one("z", S::ScalarFlux_z, V::VecFlux_z)};
        }
        else
            return NoHall{};
    }
    CT_t ct_(std::string const& d, S const sf, V const vf)
    {
        return CT_t{VecField{*this, "ct_vt_" + d, vf}, store_("ct_aL_" + d, sf),
                    store_("ct_aR_" + d, sf), store_("ct_dL_" + d, sf), store_("ct_dR_" + d, sf)};
    }

    // fn(grid) for every grid but the states' and old's: what used to start at 0
    void for_each_step_grid_(auto&& fn)
    {
        auto const vector = [&](VecField& v) {
            for (auto& g : v.grids)
                fn(g);
        };
        for (auto* v : {&E, &butcherE, &flux_sum_E, &J, &E_diss})
            vector(*v);
        for (auto* faces : {&fluxes, &butcher, &flux_sum})
            for (auto& f : *faces)
            {
                fn(f.F_rho);
                vector(f.F_rhoV);
                fn(f.F_Etot);
            }
        for (auto& c : ct)
        {
            vector(c.vt);
            for (auto* g : {&c.aL, &c.aR, &c.dL, &c.dR})
                fn(*g);
        }
        if constexpr (hall)
            for (auto& h : hall_ct)
            {
                vector(h.jt);
                fn(h.rhot);
            }
    }
};

// the coupling's vector fields, where the patch has them (coupling_storage.hpp)
template<auto opts>
    requires(not opts.hybrid_enabled)
void for_each_coupling_vector(MHDPatch<opts>&, auto&&)
{
}
template<auto opts>
    requires(opts.hybrid_enabled)
void for_each_coupling_vector(MHDPatch<opts>& patch, auto&& vector)
{
    if (patch.coupling.under)
        vector(patch.coupling.under->E_old);
}

// a patch of the finest MHD level, a hybrid level over it: its coupling storage
template<auto opts>
    requires(opts.hybrid_enabled)
void make_under_hybrid(MHDPatch<opts>& patch)
{
    patch.coupling.under.emplace(patch.layout);
}

// a level's step start (prepare_step): E into E_old on the patches under a hybrid level (the
//  finest MHD level's), one level copy; nothing without the hybrid model
template<auto opts>
    requires(not opts.hybrid_enabled)
void keep_E_old(auto&&)
{
}
template<auto opts>
    requires(opts.hybrid_enabled)
void keep_E_old(auto&& level)
{
    core::level_copy<opts.alloc_mode>(
        level,
        [](auto& patch, auto& f) {
            if (patch.coupling.under)
                f.add(patch.coupling.under->E_old);
        },
        [](auto& patch, auto& f) {
            if (patch.coupling.under)
                f.add(patch.E);
        });
}

} // namespace plamn::models

#endif // PLAMN_MODELS_MHD_PATCH_HPP
