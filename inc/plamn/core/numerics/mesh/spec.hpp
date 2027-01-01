#ifndef PLAMN_CORE_NUMERICS_MESH_SPEC_HPP
#define PLAMN_CORE_NUMERICS_MESH_SPEC_HPP

// what a gather reads or a scatter writes: a caller's constexpr list of fields by centering, no
//  physical quantities: doc/core/numerics/mesh_ops.md

#include "plamn/core/models/quantities/quantity.hpp"
#include "plamn/core/numerics/mesh/stencil.hpp"

#include "damn/core/geometry/centering.hpp"

#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

namespace plamn::core::mesh
{
// no factor after the weights
struct NoFactor
{
};

// a scattered field: at a node of its centering scale(particle, coef) times the node's weights
//  (x first), then times factor(particle) unless NoFactor
template<auto centering_, typename Scale, typename Factor = NoFactor>
struct Deposit
{
    auto static constexpr centering  = centering_;
    using Scale_t                    = Scale;
    using Factor_t                   = Factor;
    auto static constexpr has_factor = not std::is_same_v<Factor, NoFactor>;

    Scale scale{};
    Factor factor{};
};

// a gathered field: its value at the particle; centering_: per direction a Centering, or a
//  Weighing (averaged_on_dual)
template<auto centering_>
struct Read
{
    auto static constexpr centering = centering_;
};

// the entries of a gather or a scatter, in the order of the fields given to it
template<typename... Entries>
struct Spec
{
    auto static constexpr size = sizeof...(Entries);
    using Entries_t            = std::tuple<Entries...>;

    template<std::size_t i>
    using Entry = std::tuple_element_t<i, Entries_t>;

    // the centerings the stencil needs
    static constexpr Centerings centerings();

    // entry j walks with entry i: deposits of the same centering and the same scale
    template<std::size_t i, std::size_t j>
    static constexpr bool fused()
        requires(requires {
            typename Entry<i>::Scale_t;
            typename Entry<j>::Scale_t;
        });
    template<std::size_t i, std::size_t j>
    static constexpr bool fused(); // reads: one walk each

    // the entries walking with entry i: i and the later ones fused with it, and their count
    template<std::size_t i>
    static constexpr auto members();

    // entry i leads its walk: no earlier entry it fuses with
    template<std::size_t i>
    static constexpr bool leads();
};

template<auto centering, typename Scale, typename Factor = NoFactor>
constexpr auto deposit(Scale, Factor = {});

template<auto centering>
constexpr auto read();

template<typename... Entries>
constexpr auto spec(Entries...);


template<typename... Entries>
constexpr Centerings Spec<Entries...>::centerings()
{
    Centerings out;
    auto const add_one = [&]<typename C>(C const cd) {
        if constexpr (std::is_same_v<C, Weighing>)
            (cd == Weighing::primal ? out.primal
             : cd == Weighing::dual ? out.dual
                                    : out.averaged) = true;
        else
            (cd == Centering::primal ? out.primal : out.dual) = true;
    };
    auto const add = [&](auto const& c) {
        for (auto const cd : c)
            add_one(cd);
    };
    (add(Entries::centering), ...);
    return out;
}

template<typename... Entries>
template<std::size_t i, std::size_t j>
constexpr bool Spec<Entries...>::fused()
    requires(requires {
        typename Entry<i>::Scale_t;
        typename Entry<j>::Scale_t;
    })
{
    return Entry<i>::centering == Entry<j>::centering
           and std::is_same_v<typename Entry<i>::Scale_t, typename Entry<j>::Scale_t>;
}
template<typename... Entries>
template<std::size_t i, std::size_t j>
constexpr bool Spec<Entries...>::fused()
{
    return false;
}

template<typename... Entries>
template<std::size_t i>
constexpr auto Spec<Entries...>::members()
{
    return []<std::size_t... j>(std::index_sequence<j...>) {
        std::array<std::size_t, size> out{};
        std::size_t n = 0;
        ((j == i or (j > i and fused<i, j>()) ? (out[n++] = j, 0) : 0), ...);
        return std::pair{out, n};
    }(std::make_index_sequence<size>{});
}

template<typename... Entries>
template<std::size_t i>
constexpr bool Spec<Entries...>::leads()
{
    return []<std::size_t... j>(std::index_sequence<j...>) {
        return (... and not fused<j, i>());
    }(std::make_index_sequence<i>{});
}

template<auto centering, typename Scale, typename Factor>
constexpr auto deposit(Scale, Factor)
{
    return Deposit<centering, Scale, Factor>{};
}

template<auto centering>
constexpr auto read()
{
    return Read<centering>{};
}

template<typename... Entries>
constexpr auto spec(Entries...)
{
    return Spec<Entries...>{};
}

} // namespace plamn::core::mesh

#endif // PLAMN_CORE_NUMERICS_MESH_SPEC_HPP
