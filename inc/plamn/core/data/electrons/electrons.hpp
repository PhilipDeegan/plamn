#ifndef PLAMN_ELECTRONS_HPP
#define PLAMN_ELECTRONS_HPP

#include "plamn/initializer/data_provider.hpp"

#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/data/vecfield/vecfield_component.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"

#include "damn/core/def/damn_config.hpp"

#include <array>
#include <tuple>
#include <type_traits>
#include <utility>

namespace plamn::core
{


// what one patch's Ve needs on the device: plain views
template<typename Field_t, typename VecFieldJ_t, typename VecField_t, typename Box_t>
struct VelocityItem
{
    Field_t Ne;
    VecFieldJ_t J;
    VecField_t F, Ve;
    std::array<Box_t, 3> boxes;
};
template<typename Field_t, typename VecFieldJ_t, typename VecField_t, typename Box_t>
VelocityItem(Field_t, VecFieldJ_t, VecField_t, VecField_t, std::array<Box_t, 3>)
    -> VelocityItem<Field_t, VecFieldJ_t, VecField_t, Box_t>;

// a VelocityItem of views (Ne, J, F, Ve) over box, each component's
auto make_velocity_item(auto const& box, auto&&... views);

// Ve = (sum_s q_s F_s - J) / Ne, Ne the total ion charge density, on Ne's domain box: a field
//  transformer (core/numerics/field_transform.hpp; a level's: models/level_transform.hpp). The
//  ion bulk velocity is mass weighted and cannot be used here (the multi species momentum fix)
struct ElectronVelocityTransformer
{
    static auto item(auto const& layout, auto const& Ne, auto const& J, auto const& F,
                     auto const& Ve)
    {
        return make_velocity_item(domain_box(layout, Ne), Ne, J, F, Ve);
    }

    static void kernel(auto&& run)
    {
        using S = HybridQuantity::Scalar;
        run([] DAMN_ALL(auto& it, auto const c, auto const& ijk) {
            if (c == 0)
                it.Ve(Component::X)(ijk)
                    = (it.F(Component::X)(ijk) - project<S::Jx, S::Vx>(it.J(Component::X), ijk))
                      / it.Ne(ijk);
            else if (c == 1)
                it.Ve(Component::Y)(ijk)
                    = (it.F(Component::Y)(ijk) - project<S::Jy, S::Vy>(it.J(Component::Y), ijk))
                      / it.Ne(ijk);
            else
                it.Ve(Component::Z)(ijk)
                    = (it.F(Component::Z)(ijk) - project<S::Jz, S::Vz>(it.J(Component::Z), ijk))
                      / it.Ne(ijk);
        });
    }
};

auto make_velocity_item(auto const& box, auto&&... views)
{
    return VelocityItem{std::forward<decltype(views)>(views)..., std::array{box, box, box}};
}

template<typename Ions>
class StandardHybridElectronFluxComputer
{
public:
    using VecField = Ions::vecfield_type;
    using Field    = Ions::field_type;
    using Layout   = Ions::layout_type;
    using Scalar   = std::decay_t<decltype(Layout::options)>::FieldOptions::Scalar;

    StandardHybridElectronFluxComputer(Ions& ions, VecField& J)
        : ions_{ions}
        , J_{J}
        , Ve_{"StandardHybridElectronFluxComputer_Ve", HybridQuantity::Vector::V}
    {
    }

    //-------------------------------------------------------------------------
    //                  start the ResourcesUser interface
    //-------------------------------------------------------------------------


    MKN_KUL_FN_SIG_RET bool isUsable() const
    {
        return ions_.isUsable() && J_.isUsable() && Ve_.isUsable();
    }

    MKN_KUL_FN_SIG_RET bool isSettable() const
    {
        return Ve_.isSettable() && ions_.isSettable() && J_.isSettable();
    }

    MKN_KUL_FN_SIG_RET auto getCompileTimeResourcesViewList() const
    {
        return std::forward_as_tuple(Ve_, ions_, J_);
    }

    MKN_KUL_FN_SIG_RET auto getCompileTimeResourcesViewList()
    {
        return std::forward_as_tuple(Ve_, ions_, J_);
    }

    //-------------------------------------------------------------------------
    //                  ends the ResourcesUser interface
    //-------------------------------------------------------------------------




    MKN_KUL_FN_SIG_RET Field const& density() const { return ions_.chargeDensity(); }

    MKN_KUL_FN_SIG_RET Field& density() { return ions_.chargeDensity(); }


    MKN_KUL_FN_SIG_RET VecField& velocity() { return Ve_; }


    auto& getIons() const { return ions_; }

private:
    Ions ions_;
    VecField J_;
    VecField Ve_;
};



template<typename Ions>
class ElectronMomentModel
{
    using VecField     = Ions::vecfield_type;
    using Field        = Ions::field_type;
    using Layout       = Ions::layout_type;
    using FluxComputer = StandardHybridElectronFluxComputer<Ions>;

public:
    ElectronMomentModel(plamn::initializer::Dict const& /*dict*/, Ions& ions, VecField& J)
        : fluxComput_{ions, J}
        , Pe_{"Pe", HybridQuantity::Scalar::P}
    {
    }

    //-------------------------------------------------------------------------
    //                  start the ResourcesUser interface
    //-------------------------------------------------------------------------

    MKN_KUL_FN_SIG_RET bool isUsable() const { return fluxComput_.isUsable() and Pe_.isUsable(); }

    MKN_KUL_FN_SIG_RET bool isSettable() const { return fluxComput_.isSettable(); }

    MKN_KUL_FN_SIG_RET auto getCompileTimeResourcesViewList() const
    {
        return std::forward_as_tuple(fluxComput_, Pe_);
    }

    MKN_KUL_FN_SIG_RET auto getCompileTimeResourcesViewList()
    {
        return std::forward_as_tuple(fluxComput_, Pe_);
    }

    //-------------------------------------------------------------------------
    //                  ends the ResourcesUser interface
    //-------------------------------------------------------------------------


    MKN_KUL_FN_SIG_RET Field const& density() const { return fluxComput_.density(); }

    MKN_KUL_FN_SIG_RET Field& density() { return fluxComput_.density(); }


    MKN_KUL_FN_SIG_RET VecField const& velocity() const { return fluxComput_.velocity(); }

    MKN_KUL_FN_SIG_RET VecField& velocity() { return fluxComput_.velocity(); }


    // Pe: the model's closure writes it for a whole level (solver/hybrid/electron/closures.hpp)
    MKN_KUL_FN_SIG_RET Field const& pressure() const { return Pe_; }
    MKN_KUL_FN_SIG_RET Field& pressure() { return Pe_; }



private:
    FluxComputer fluxComput_;
    Field Pe_;
};



template<typename Ions>
class Electrons
{
    using VecField = Ions::vecfield_type;
    using Field    = Ions::field_type;
    using Layout   = Ions::layout_type;

public:
    Electrons(plamn::initializer::Dict const& dict, Ions& ions, VecField& J)
        : momentModel_{dict, ions, J}
    {
    }


    // Ve: ElectronVelocityTransformer, Pe: the model's closure, for a whole level
    //  (solver/hybrid/advance.hpp, solver/hybrid/electron/closures.hpp)

    //-------------------------------------------------------------------------
    //                  start the ResourcesUser interface
    //-------------------------------------------------------------------------

    MKN_KUL_FN_SIG_RET bool isUsable() const { return momentModel_.isUsable(); }

    MKN_KUL_FN_SIG_RET bool isSettable() const { return momentModel_.isSettable(); }

    MKN_KUL_FN_SIG_RET auto getCompileTimeResourcesViewList() const
    {
        return std::forward_as_tuple(momentModel_);
    }

    MKN_KUL_FN_SIG_RET auto getCompileTimeResourcesViewList()
    {
        return std::forward_as_tuple(momentModel_);
    }



    //-------------------------------------------------------------------------
    //                  ends the ResourcesUser interface
    //-------------------------------------------------------------------------




    MKN_KUL_FN_SIG_RET Field const& density() const { return momentModel_.density(); }
    MKN_KUL_FN_SIG_RET VecField const& velocity() const { return momentModel_.velocity(); }
    MKN_KUL_FN_SIG_RET Field const& pressure() const { return momentModel_.pressure(); }


    MKN_KUL_FN_SIG_RET Field& density() { return momentModel_.density(); }
    MKN_KUL_FN_SIG_RET VecField& velocity() { return momentModel_.velocity(); }
    MKN_KUL_FN_SIG_RET Field& pressure() { return momentModel_.pressure(); }

private:
    ElectronMomentModel<Ions> momentModel_;
};

} // namespace plamn::core


#endif
