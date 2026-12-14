#ifndef PLAMN_CORE_DATA_PARTICLES_STORAGE_SOA_ZIP_HPP
#define PLAMN_CORE_DATA_PARTICLES_STORAGE_SOA_ZIP_HPP

#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particles_def.hpp"

#include "damn/core/def/damn_config.hpp"

#include "mkn/kul/for.hpp"
#include "mkn/kul/zip/tuple.hpp"

#if DAMN_HAVE_THRUST
#include <thrust/execution_policy.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/partition.h>
#include <thrust/tuple.h>
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <tuple> // IWYU pragma: keep (std::get on the value tuple)
#include <type_traits>
#include <utility>
// IWYU pragma: no_include <variant>


namespace plamn::core
{

// SoA particles zipped: thrust's zip iterator with thrust (its algorithms take only its type),
//  else mkn::kul::zip's, the same interface (make_zip_iterator, make_tuple, get<k>): std::
//  algorithms on the host and indexing on either side take both
namespace soa_zip = DAMN_WITH_THRUST(thrust) DAMN_WITH_THRUST_ELSE(mkn::kul::zip);

struct SoAIteratorAdaptor
{
    // get<k> of a zip reference or of the value tuple an algorithm moves: thrust's, else by ADL (a
    //  kul zip Ref: mkn::kul::zip::get, a std::tuple: std::get)
    template<std::size_t k, typename T>
    static decltype(auto) get(T&& it) DAMN_ALL
    {
        DAMN_WITH_THRUST(return thrust::get<k>(std::forward<T>(it));)
        DAMN_WITH_THRUST_ELSE(using std::get; return get<k>(std::forward<T>(it));)
    }

    // zipped particles partitioned on the host: thrust's with its zip, else std::partition
    template<typename It, typename Pred>
    static It partition(It const first, It const last, Pred const& pred)
    {
        DAMN_WITH_THRUST(return thrust::partition(thrust::host, first, last, pred);)
        DAMN_WITH_THRUST_ELSE(return std::partition(first, last, pred);)
    }

    template<typename Particles>
    static auto soa_tuple(Particles& v, std::size_t const idx)
    {
        auto constexpr static dim = Particles::dimension;

        // weight, iCell[dim], delta[dim], v[3]: as soa_as_tuple
        if constexpr (dim == 1)
            return soa_zip::make_tuple(&v.weight_[idx],   // 0
                                       &v.iCell_[0][idx], // 1
                                       &v.delta_[0][idx], // 2
                                       &v.v_[0][idx],     // 3
                                       &v.v_[1][idx],     // 4
                                       &v.v_[2][idx]      // 5
            );

        if constexpr (dim == 2)
            return soa_zip::make_tuple(&v.weight_[idx],   // 0
                                       &v.iCell_[0][idx], // 1
                                       &v.iCell_[1][idx], // 2
                                       &v.delta_[0][idx], // 3
                                       &v.delta_[1][idx], // 4
                                       &v.v_[0][idx],     // 5
                                       &v.v_[1][idx],     // 6
                                       &v.v_[2][idx]      // 7
            );

        if constexpr (dim == 3)
            return soa_zip::make_tuple(&v.weight_[idx],   // 0
                                       &v.iCell_[0][idx], // 1
                                       &v.iCell_[1][idx], // 2
                                       &v.iCell_[2][idx], // 3
                                       &v.delta_[0][idx], // 4
                                       &v.delta_[1][idx], // 5
                                       &v.delta_[2][idx], // 6
                                       &v.v_[0][idx],     // 7
                                       &v.v_[1][idx],     // 8
                                       &v.v_[2][idx]      // 9
            );
    }

    template<typename Particles>
    auto static make(Particles& particles, std::size_t const idx = 0) DAMN_ALL
    {
        return soa_zip::make_zip_iterator(soa_tuple(particles, idx));
    }


    template<typename T>
    static auto& weight(T&& it) DAMN_ALL
    {
        return get<0>(it);
    }
    // the cell of a zipped particle, per component columns: a copy, const so writing through it
    //  doesn't compile, writers use the columns
    template<typename T>
    static decltype(auto) iCell(T&& it) DAMN_ALL // decltype(auto) keeps the const
    {
        // 1 + 2 * dim + 3 columns
        auto constexpr dim = (DAMN_WITH_THRUST(thrust::tuple_size<std::decay_t<T>>::value)
                                  DAMN_WITH_THRUST_ELSE(std::tuple_size_v<std::decay_t<T>>)
                              - 4)
                             / 2;
        using Cell_t       = std::array<int, dim> const;
        return Cell_t{mkn::kul::for_N<dim, mkn::kul::for_N_R_mode::make_array>(
            [&](auto d) -> int { return get<1 + d>(it); })};
    }
    template<std::uint8_t dim, std::uint8_t idx = 0, typename T>
    static auto& delta(T&& it) DAMN_ALL
    {
        return get<1 + dim + idx>(it);
    }

    template<std::uint8_t dim, typename T>
    static auto fdelta(T&& it) DAMN_ALL
    {
        return mkn::kul::for_N<dim, mkn::kul::for_N_R_mode::make_array>(
            [&](auto d) { return SoAIteratorAdaptor::template delta<dim, d>(it); });
    }

    template<std::uint8_t dim, std::uint8_t idx = 0, typename T>
    static auto& v(T&& it) DAMN_ALL
    {
        // 1d start = 3  // 1 + 2 * 1 == 3
        // 3d start = 7  // 1 + 2 * 3 == 7

        return get<1 + 2 * dim + idx>(it);
    }

    template<std::uint8_t dim, typename T>
    static auto fv(T&& it) DAMN_ALL
    {
        return mkn::kul::for_N<3, mkn::kul::for_N_R_mode::make_array>(
            [&](auto d) { return SoAIteratorAdaptor::template v<dim, d>(it); });
    }
};


template<typename SoAParticles_t>
struct SoAZipParticle
{
    auto constexpr static dim       = SoAParticles_t::dimension;
    auto constexpr static dimension = dim; // a particle's, as Particle<dim>
    using Iterator = std::decay_t<decltype(SoAIteratorAdaptor::template make<SoAParticles_t>(
        std::declval<SoAParticles_t&>()))>;

    SoAZipParticle(SoAParticles_t& ps, std::size_t const& i) DAMN_ALL
        : it{SoAIteratorAdaptor::make(ps, i)}
    {
    }

    void set(auto that) { it = that.it; }

    auto& weight() DAMN_ALL { return SoAIteratorAdaptor::weight(*it); }
    auto& weight() const DAMN_ALL { return SoAIteratorAdaptor::weight(*it); }
    decltype(auto) iCell() const DAMN_ALL { return SoAIteratorAdaptor::iCell(*it); }
    // copies, as iCell(): a particle to copy (push_back); writers use the columns
    auto delta() const DAMN_ALL { return fdelta(); }
    auto v() const DAMN_ALL { return fv(); }
    auto fdelta() const DAMN_ALL { return SoAIteratorAdaptor::template fdelta<dim>(*it); }
    auto fv() const DAMN_ALL { return SoAIteratorAdaptor::template fv<dim>(*it); }

    Iterator it;
};



template<typename SoAParticles_t>
struct SoAZipConstParticle
{
    auto constexpr static dim       = SoAParticles_t::dimension;
    auto constexpr static dimension = dim; // a particle's, as Particle<dim>
    using Iterator = std::decay_t<decltype(SoAIteratorAdaptor::template make<SoAParticles_t>(
        std::declval<SoAParticles_t&>()))>;

    SoAZipConstParticle(SoAParticles_t& ps, std::size_t const& i) DAMN_ALL
        : it{SoAIteratorAdaptor::make(ps, i)}
    {
    }
    void set(auto that) { it = that.it; }

    auto& weight() const DAMN_ALL { return SoAIteratorAdaptor::weight(*it); }
    decltype(auto) iCell() const DAMN_ALL { return SoAIteratorAdaptor::iCell(*it); }
    // copies, as iCell(): a particle to copy (push_back); writers use the columns
    auto delta() const DAMN_ALL { return fdelta(); }
    auto v() const DAMN_ALL { return fv(); }

    auto fdelta() const DAMN_ALL { return SoAIteratorAdaptor::template fdelta<dim>(*it); }
    auto fv() const DAMN_ALL { return SoAIteratorAdaptor::template fv<dim>(*it); }

    auto copy() const DAMN_ALL
    {
        return Particle<dim>{
            weight(), iCell(),
            mkn::kul::for_N<dim, mkn::kul::for_N_R_mode::make_array>(
                [&](auto d) { return SoAIteratorAdaptor::template delta<dim, d>(*it); }),
            mkn::kul::for_N<3, mkn::kul::for_N_R_mode::make_array>(
                [&](auto d) -> auto& { return SoAIteratorAdaptor::template v<dim, d>(*it); })};
    }

    Iterator it;
};




template<typename SoAParticles_t, bool _is_const = false>
struct SoAZipParticle_t
{
    bool static constexpr is_const
        = _is_const || std::is_const_v<std::remove_reference_t<SoAParticles_t>>;

    using value_type = std::conditional_t<is_const, SoAZipConstParticle<SoAParticles_t const>,
                                          SoAZipParticle<SoAParticles_t>>;
};


template<typename Particles>
auto particle_zip_iterator(Particles& ps, std::size_t const i)
{
    using enum LayoutMode;
    if constexpr (is_soa(Particles::layout_mode))
        return typename SoAZipParticle_t<Particles>::value_type{ps, i};
    else
        throw std::runtime_error("no impl");
}


} // namespace plamn::core


#endif /* PLAMN_CORE_DATA_PARTICLES_STORAGE_SOA_ZIP_HPP */
