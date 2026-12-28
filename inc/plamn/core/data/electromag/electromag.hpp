#ifndef PLAMN_CORE_DATA_ELECTROMAG_ELECTROMAG_HPP
#define PLAMN_CORE_DATA_ELECTROMAG_ELECTROMAG_HPP

#include "plamn/initializer/data_provider.hpp"

#include "plamn/core/def.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"

#include "damn/core/data/grid/field_tiles.hpp"
#include "damn/core/data/grid/tensorfield.hpp"
#include "damn/core/def/damn_config.hpp"

#include "dict.hpp"

#include <cstddef>
#include <string>
#include <tuple>

namespace plamn::core::basic
{
template<typename VecFieldT>
class Electromag
{
public:
    using vecfield_type                    = VecFieldT;
    static constexpr std::size_t dimension = VecFieldT::dimension;

    template<typename V>
    auto as(auto&& a, auto&&... args) DAMN_ALL
    {
        return V{{a(E, args...)}, {a(B, args...)}};
    }

    template<typename V>
    auto as(auto&& a, auto&&... args) const DAMN_ALL
    {
        return V{{a(E, args...)}, {a(B, args...)}};
    }

    VecFieldT E, B;
};

// its vecfields' plain views (damn::core::untiled_view's hook)
template<typename VecFieldT>
auto untiled_view_of(Electromag<VecFieldT> const& em)
{
    using V_t = decltype(damn::core::untiled_view(em.E));
    return Electromag<V_t>{damn::core::untiled_view(em.E), damn::core::untiled_view(em.B)};
}
} // namespace plamn::core::basic


namespace plamn::core
{
template<typename VecFieldT>
class Electromag : public basic::Electromag<VecFieldT>
{
public:
    using Super = basic::Electromag<VecFieldT>;
    using Super::B;
    using Super::E;
    using vecfield_type                    = VecFieldT;
    static constexpr std::size_t dimension = VecFieldT::dimension;

    explicit Electromag(std::string name)
        : Super{{name + "_E", HybridQuantity::Vector::E}, {name + "_B", HybridQuantity::Vector::B}}
    {
    }

    explicit Electromag(plamn::initializer::Dict const& dict)
        : Super{{dict["name"].template to<std::string>() + "_"
                     + dict["electric"]["name"].template to<std::string>(),
                 HybridQuantity::Vector::E},
                {dict["name"].template to<std::string>() + "_"
                     + dict["magnetic"]["name"].template to<std::string>(),
                 HybridQuantity::Vector::B}}
    {
    }

    // initialization from the input: core/models/electromag_initializer.hpp


    //-------------------------------------------------------------------------
    //                  start the ResourcesUser interface
    //-------------------------------------------------------------------------

    MKN_KUL_FN_SIG_RET bool isUsable() const { return E.isUsable() && B.isUsable(); }

    MKN_KUL_FN_SIG_RET bool isSettable() const { return E.isSettable() && B.isSettable(); }

    MKN_KUL_FN_SIG_RET auto getCompileTimeResourcesViewList() const
    {
        return std::forward_as_tuple(E, B);
    }

    MKN_KUL_FN_SIG_RET auto getCompileTimeResourcesViewList()
    {
        return std::forward_as_tuple(E, B);
    }


    //-------------------------------------------------------------------------
    //                  ends the ResourcesUser interface
    //-------------------------------------------------------------------------

    void copyData(Electromag const& source)
    {
        E.copyData(source.E);
        B.copyData(source.B);
    }


    auto operator()() { return std::forward_as_tuple(E, B); }
    auto operator()() const { return std::forward_as_tuple(E, B); }




    Super& super() { return *this; }
    Super const& super() const { return *this; }
    auto& operator*() { return super(); }
    auto& operator*() const { return super(); }


private:
};

void check_electromag([[maybe_unused]] auto const& em) DAMN_ALL
{
#if DAMN_DEBUG && !DAMN_HAVE_GPU
    check_tensor_field(em.E);
    check_tensor_field(em.B);
#endif
}
} // namespace plamn::core


#endif
