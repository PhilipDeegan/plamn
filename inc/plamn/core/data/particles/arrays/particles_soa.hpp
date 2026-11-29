#ifndef PLAMN_CORE_DATA_PARTICLES_PARTICLES_SOA_HPP
#define PLAMN_CORE_DATA_PARTICLES_PARTICLES_SOA_HPP

#include "damn/core/vector.hpp"
#include "damn/core/memory/span.hpp"
#include "mkn/kul/for.hpp"
#include "mkn/kul/tuple.hpp"
#include "damn/core/sys/monitoring.hpp"
#include "damn/core/def/damn_config.hpp"
#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/data/particles/arrays/particles_soa_thrust.hpp" // IWYU pragma: keep
#include "damn/core/memory/allocators.hpp"

#if defined(MKN_WITH_MKN_AVX) // the arrays' alignment
#include "mkn/avx/def.hpp"
#endif

#include <cassert>
#include <tuple>
#include <type_traits>
#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <utility>

namespace plamn::core
{

template<std::size_t dim>
static auto soa_as_tuple(auto& v)
{
    // every component its own container: weight, iCell[dim], delta[dim], v[3]
    auto tup = std::tuple_cat(std::forward_as_tuple(v.weight_),
                              mkn::kul::for_N<dim, mkn::kul::for_N_R_mode::forward_tuple>(
                                  [&](auto i) -> auto& { return v.iCell_[i]; }),
                              mkn::kul::for_N<dim, mkn::kul::for_N_R_mode::forward_tuple>(
                                  [&](auto i) -> auto& { return v.delta_[i]; }),
                              mkn::kul::for_N<3, mkn::kul::for_N_R_mode::forward_tuple>(
                                  [&](auto i) -> auto& { return v.v_[i]; }) //
    );

    static_assert(std::tuple_size_v<decltype(tup)> == 1 + dim + dim + 3); // 6, 8, 10

    return tup;
}

// what a column is, per storage mode: the same columns (weight, iCell[dim], delta[dim], v[3])
//  over pointers (a span: memory owned elsewhere, e.g. numpy arrays), vectors, or fixed arrays
template<auto _const_>
struct SpanColumn
{
    template<typename T>
    using type                         = std::conditional_t<_const_, T const*, T*>;
    static constexpr std::size_t align = 1;
};

template<auto alloc_mode>
struct VectorColumn
{
    template<typename T>
    using type                         = damn::Vector<T, particle_allocation(alloc_mode)>;
    static constexpr std::size_t align = 1;
};

// aligned as mkn::avx's arrays (a staging buffer's columns loaded on lanes), no fill
template<std::size_t n>
struct ArrayColumn
{
    template<typename T>
    using type = std::array<T, n>;
#if defined(MKN_WITH_MKN_AVX)
    static constexpr std::size_t align = mkn::avx::Options::ALIGN();
#else
    static constexpr std::size_t align = alignof(double);
#endif
};


template<std::size_t dim, typename Column>
struct SoAColumns
{
    auto static constexpr dimension = dim;

    template<typename T>
    using column_t = typename Column::template type<T>;

    template<typename T>
    static constexpr std::size_t align = std::max(Column::align, alignof(T));

    auto as_tuple() DAMN_ALL { return soa_as_tuple<dim>(*this); }
    auto as_tuple() const DAMN_ALL { return soa_as_tuple<dim>(*this); }

    alignas(align<column_t<double>>) column_t<double> weight_;
    alignas(align<column_t<int>>) std::array<column_t<int>, dim> iCell_;
    alignas(align<column_t<double>>) std::array<column_t<double>, dim> delta_;
    alignas(align<column_t<double>>) std::array<column_t<double>, 3> v_;
};


// a view of particles [beg, beg + siz) of a columns owner (vector, array or span), pointer per
//  column
template<typename Columns, auto alloc_mode_>
struct ColumnsSpan : public Columns
{
    static_assert(std::is_same_v<decltype(alloc_mode_), damn::AllocatorMode>);

    auto static constexpr alloc_mode   = alloc_mode_;
    auto static constexpr storage_mode = StorageMode::SPAN;

    using SIZE_T = damn::core::default_span_size_t;

    ColumnsSpan() = default;

    template<typename Src>
    ColumnsSpan(Src&& src, std::size_t const& beg, std::size_t const& siz);

    template<typename Src>
    ColumnsSpan(Src&& src, std::size_t const& siz);

    template<typename Src>
    ColumnsSpan(Src&& src)
        requires(!std::is_same_v<std::decay_t<Src>, ColumnsSpan> // not copies
                 and requires { is_soa(std::decay_t<Src>::layout_mode); }
                 and is_soa(std::decay_t<Src>::layout_mode));

    auto size() const DAMN_ALL { return size_; }
    void clear() DAMN_ALL { size_ = 0; }
    void resize(std::size_t const& s) { size_ = s; }
    void pop_back() DAMN_ALL { --size_; }
    auto size_address() DAMN_ALL { return &size_; }

    // src's columns are vectors, arrays, or pointers if src is itself a span
    template<typename Src>
    void reset(Src& src);

    SIZE_T size_;
};


template<typename Columns, auto alloc_mode_>
struct ColumnsVector : public Columns
{
    auto static constexpr storage_mode = StorageMode::VECTOR;
    auto static constexpr alloc_mode   = alloc_mode_;

    template<typename T>
    using container_t = typename Columns::template column_t<T>;

    ColumnsVector() {}
    ColumnsVector(std::size_t size); // every column sized

    auto size() const DAMN_ALL { return this->weight_.size(); }
    void pop_back();
    void clear();

    // damn::resize_columns: past the capacity half as much again (appends grow a little each
    //  step), the columns' regrow copies queued before any old buffer is freed: one wait
    void resize(std::size_t const& size);

    template<auto type>
    void on_appended()
    {
    }
};


template<std::size_t dim, auto alloc_mode, auto _const_ = 0>
using SoASpan = ColumnsSpan<SoAColumns<dim, SpanColumn<_const_>>, alloc_mode>;

template<std::size_t dim, auto alloc_mode>
using SoAVector = ColumnsVector<SoAColumns<dim, VectorColumn<alloc_mode>>, alloc_mode>;


template<std::size_t dim, std::size_t size_>
struct SoAArray : public SoAColumns<dim, ArrayColumn<size_>>
{
    auto static constexpr storage_mode = StorageMode::ARRAY;
    auto static constexpr is_vector    = false;

    auto constexpr static size() { return size_; }

    // particle idx of src into slot dst
    template<typename Particles_t>
    void assign(Particles_t const& src, std::size_t const idx, std::size_t const dst) DAMN_ALL;

    // a particle into slot dst
    template<typename Particle_t>
    void assign(Particle_t const& src, std::size_t const dst) DAMN_ALL;

#if DAMN_HAVE_THRUST
    auto operator[](std::size_t const& s) DAMN_ALL { return SoAZipParticle(*this, s); }
    auto operator[](std::size_t const& s) const DAMN_ALL { return SoAZipConstParticle(*this, s); }
#endif
};


namespace detail
{
    // a column's first element: the pointer itself, or a container's data()
    auto column_data(auto& column) DAMN_ALL
    {
        if constexpr (std::is_pointer_v<std::decay_t<decltype(column)>>)
            return column;
        else
            return column.data();
    }

    template<std::size_t dim>
    void write_particle(auto& columns, std::size_t const dst, double const weight, auto const& cell,
                        auto const& delta, auto const& v) DAMN_ALL
    {
        columns.weight_[dst] = weight;
        mkn::kul::for_N<dim>([&](auto vi) { columns.iCell_[vi][dst] = cell[vi]; });
        mkn::kul::for_N<dim>([&](auto vi) { columns.delta_[vi][dst] = delta[vi]; });
        mkn::kul::for_N<3>([&](auto vi) { columns.v_[vi][dst] = v[vi]; });
    }
} // namespace detail


template<typename Columns, auto alloc_mode_>
template<typename Src>
ColumnsSpan<Columns, alloc_mode_>::ColumnsSpan(Src&& src, std::size_t const& beg,
                                               std::size_t const& siz)
{
    reset(src);
    mkn::kul::apply(this->as_tuple(), [&](auto& column) { column += beg; });
    size_ = siz;
}

template<typename Columns, auto alloc_mode_>
template<typename Src>
ColumnsSpan<Columns, alloc_mode_>::ColumnsSpan(Src&& src, std::size_t const& siz)
    : ColumnsSpan{src, 0, siz}
{
}

template<typename Columns, auto alloc_mode_>
template<typename Src>
ColumnsSpan<Columns, alloc_mode_>::ColumnsSpan(Src&& src)
    requires(!std::is_same_v<std::decay_t<Src>, ColumnsSpan>
             and requires { is_soa(std::decay_t<Src>::layout_mode); }
             and is_soa(std::decay_t<Src>::layout_mode))
    : ColumnsSpan{src, 0, src.size()}
{
}

template<typename Columns, auto alloc_mode_>
template<typename Src>
void ColumnsSpan<Columns, alloc_mode_>::reset(Src& src)
{
    auto self = this->as_tuple();
    auto that = src.as_tuple();
    mkn::kul::for_N<std::tuple_size_v<decltype(self)>>(
        [&](auto i) { std::get<i>(self) = detail::column_data(std::get<i>(that)); });
    size_ = src.size();
}


template<typename Columns, auto alloc_mode_>
ColumnsVector<Columns, alloc_mode_>::ColumnsVector(std::size_t size)
{
    resize(size);
}

template<typename Columns, auto alloc_mode_>
void ColumnsVector<Columns, alloc_mode_>::pop_back()
{
    mkn::kul::apply(this->as_tuple(), [](auto& column) { column.pop_back(); });
}

template<typename Columns, auto alloc_mode_>
void ColumnsVector<Columns, alloc_mode_>::clear()
{
    mkn::kul::apply(this->as_tuple(), [](auto& column) { column.clear(); });
}

template<typename Columns, auto alloc_mode_>
void ColumnsVector<Columns, alloc_mode_>::resize(std::size_t const& size)
{
    std::apply([&](auto&... column) { damn::resize_columns(size, true, column...); },
               this->as_tuple());
}


template<std::size_t dim, std::size_t size_>
template<typename Particles_t>
void SoAArray<dim, size_>::assign(Particles_t const& src, std::size_t const idx,
                                  std::size_t const dst) DAMN_ALL
{
    assert(dst < size_);
    assert(idx < src.size());
    detail::write_particle<dim>(*this, dst, src.weight(idx), src.iCell(idx), src.delta(idx),
                                src.v(idx));
}

template<std::size_t dim, std::size_t size_>
template<typename Particle_t>
void SoAArray<dim, size_>::assign(Particle_t const& src, std::size_t const dst) DAMN_ALL
{
    assert(dst < size_);
    detail::write_particle<dim>(*this, dst, src.weight(), src.iCell(), src.delta(), src.v());
}




template<typename Super_>
class SoAParticles : public Super_
{
    template<typename T>
    struct iterator_impl;

public:
    using Super                        = Super_;
    using This                         = SoAParticles<Super>;
    auto static constexpr dimension    = Super::dimension;
    auto static constexpr alloc_mode   = Super::alloc_mode;
    auto static constexpr layout_mode  = LayoutMode::SoA;
    auto static constexpr storage_mode = Super::storage_mode;

    using SIZE_T = damn::core::default_span_size_t;
    // using Particle_t = SoAParticle_crt<dimension>;
    using Super::size;

    using Span_t = SoAParticles<SoASpan<dimension, alloc_mode>>;
    friend class SoAParticles<SoASpan<dimension, alloc_mode>>;

    // template<std::size_t size>
    //  using array_type = SoAParticles<SoAArray<dimension, size>>;

    using iterator       = iterator_impl<This>;
    using const_iterator = iterator_impl<This const>;

    // public for pybind but avoid otherwise
    using Super::delta_;
    using Super::iCell_;
    using Super::weight_;

    using Super::v_;


    // not for copies (a const one would match: copies and moves stay the defaulted, trivial ones,
    //  as kernels' captures need)
    template<typename... Args>
    SoAParticles(Args&&... args)
        requires(std::is_constructible_v<Super, Args && ...>
                 and !(sizeof...(Args) == 1
                       and (std::is_same_v<std::remove_cvref_t<Args>, This> and ...)))
    DAMN_ALL : Super{std::forward<Args>(args)...}
    {
    }

    SoAParticles(iterator start, iterator end);

    SoAParticles(This const& that)    = default;
    SoAParticles(This&& that)         = default;
    This& operator=(This&& that)      = default;
    This& operator=(This const& that) = default;


    auto& weight(std::size_t i) const DAMN_ALL { return weight_[i]; }
    auto& weight(std::size_t i) DAMN_ALL { return weight_[i]; }

    // per component storage: a copy, const so writing through it doesn't compile,
    //  writers use iCell_[d][i]
    std::array<int, dimension> const iCell(std::size_t i) const DAMN_ALL
    {
        return mkn::kul::for_N<dimension, mkn::kul::for_N_R_mode::make_array>(
            [&](auto d) { return iCell_[d][i]; });
    }

    auto& delta(std::size_t i) const DAMN_ALL { return delta_[i]; }
    auto& delta(std::size_t i) DAMN_ALL { return delta_[i]; }

    auto& v(std::size_t i) const DAMN_ALL { return v_[i]; }
    auto& v(std::size_t i) DAMN_ALL { return v_[i]; }

    auto& weight() DAMN_ALL { return weight_; }
    auto& iCell() DAMN_ALL { return iCell_; }
    auto& delta() DAMN_ALL { return delta_; }
    auto& v() DAMN_ALL { return v_; }

    auto& weight() const DAMN_ALL { return weight_; }
    auto& iCell() const DAMN_ALL { return iCell_; }
    auto& delta() const DAMN_ALL { return delta_; }
    auto& v() const DAMN_ALL { return v_; }


    // for performing the same operation across all vectors e.g. with std apply
    // auto as_tuple(std::size_t i) DAMN_ALL
    // {
    //     return std::forward_as_tuple(this->weight_[i], this->charge_[i], this->iCell_[i],
    //                                  this->delta_[i], this->v_[i]);
    // }

    // auto as_tuple(std::size_t i) const DAMN_ALL
    // {
    //     return std::forward_as_tuple(this->weight_[i], this->charge_[i], this->iCell_[i],
    //                                  this->delta_[i], this->v_[i]);
    // }

    auto as_tuple() DAMN_ALL { return soa_as_tuple<dimension>(*this); }
    auto as_tuple() const DAMN_ALL { return soa_as_tuple<dimension>(*this); }


    template<typename T, typename... Args>
    auto static it(T* t, Args&&... args) DAMN_ALL
    {
        if constexpr (storage_mode == StorageMode::SPAN)
            return iterator_impl<T>{*t, args...};
        else
            return iterator_impl<T*>{t, args...};
    }

    auto begin() const DAMN_ALL { return it(this); }
    auto begin() DAMN_ALL { return it(this); }
    auto end() const DAMN_ALL { return it(this, size()); }
    auto end() DAMN_ALL { return it(this, size()); }

    template<typename Impl, auto S = storage_mode,
             typename = std::enable_if_t<S == StorageMode::VECTOR>>
    void push_back(iterator_impl<Impl> const& iter)
    {
        this->weight_.push_back(iter.weight());
        auto const cell = iter.iCell();
        mkn::kul::for_N<dimension, mkn::kul::for_N_R_mode::forward_tuple>(
            [&](auto i) { this->iCell_[i].push_back(cell[i]); });
        mkn::kul::for_N<dimension, mkn::kul::for_N_R_mode::forward_tuple>(
            [&](auto i) { this->delta_[i].push_back(iter.template delta<dimension, i>()); });
        mkn::kul::for_N<3, mkn::kul::for_N_R_mode::forward_tuple>(
            [&](auto i) { this->v_[i].push_back(iter.template v<dimension, i>()); });
    }


    template<typename Particle_t, auto S = storage_mode,
             typename = std::enable_if_t<S == StorageMode::VECTOR>>
    void push_back(Particle_t const& particle)
    {
        this->weight_.push_back(particle.weight());
        auto const cell = particle.iCell();
        mkn::kul::for_N<dimension, mkn::kul::for_N_R_mode::forward_tuple>(
            [&](auto i) { this->iCell_[i].push_back(cell[i]); });
        mkn::kul::for_N<dimension, mkn::kul::for_N_R_mode::forward_tuple>(
            [&](auto i) { this->delta_[i].push_back(particle.delta()[i]); });
        mkn::kul::for_N<3, mkn::kul::for_N_R_mode::forward_tuple>(
            [&](auto i) { this->v_[i].push_back(particle.v()[i]); });
    }


    //     template<typename Impl, auto S = storage_mode,
    //              typename = std::enable_if_t<S == StorageMode::VECTOR>>
    //     void push_back(iterator_impl<Impl> const& particle)
    //     {
    //         Super::get_vec(this->weight_).push_back(particle.weight());
    //     //         Super::get_vec(this->iCell_).push_back(particle.iCell());
    //         Super::get_vec(this->delta_).push_back(particle.delta());
    //         Super::get_vec(this->v_).push_back(particle.v());
    //     }


    //     template<typename Particle_t, auto S = storage_mode,
    //              typename = std::enable_if_t<S == StorageMode::VECTOR>>
    //     void push_back(Particle_t const& particle)
    //     {
    //         auto const& [w, c, i, d, v] = particle;
    //         Super::get_vec(this->weight_).push_back(w);
    //         Super::get_vec(this->charge_).push_back(c);
    //         Super::get_vec(this->iCell_).push_back(i);
    //         Super::get_vec(this->delta_).push_back(d);
    //         Super::get_vec(this->v_).push_back(v);
    //     }


    // #if DAMN_HAVE_THRUST // needs thrust or no compile on non-const access

    //     template<typename Particle_t>
    //     auto emplace_back_zip(Particle_t const& particle)
    //     {
    //         Super::get_vec(this->weight_).emplace_back(particle.weight());
    //         Super::get_vec(this->charge_).emplace_back(particle.charge());
    //         Super::get_vec(this->iCell_).emplace_back(particle.iCell());
    //         Super::get_vec(this->delta_).emplace_back(particle.delta());
    //         Super::get_vec(this->v_).emplace_back(particle.v());
    //         return end() - 1;
    //     }

    //     template<typename That>
    //     auto emplace_back(SoAZipParticle<That> const& particle)
    //     {
    //         return emplace_back_zip(particle);
    //     }
    //     template<typename That>
    //     auto emplace_back(SoAZipConstParticle<That> const& particle)
    //     {
    //         return emplace_back_zip(particle);
    //     }

    // #endif


    //     template<typename Particle_t, auto S = storage_mode,
    //              typename = std::enable_if_t<S == StorageMode::VECTOR>>
    //     auto emplace_back(Particle_t const& particle)
    //     {
    //         Super::get_vec(this->weight_).emplace_back(particle.weight());
    //         Super::get_vec(this->charge_).emplace_back(particle.charge());
    //         Super::get_vec(this->iCell_).emplace_back(particle.iCell());
    //         Super::get_vec(this->delta_).emplace_back(particle.delta());
    //         Super::get_vec(this->v_).emplace_back(particle.v());
    //         return end() - 1;
    //     }

    //     template<typename That, auto S = storage_mode,
    //              typename = std::enable_if_t<S == StorageMode::VECTOR
    //                                          and That::layout_mode == LayoutMode::SoA>>
    //     void emplace_back(That const& src)
    //     {
    //         auto this_tuple = as_tuple();
    //         auto that_tuple = src.as_tuple();
    //         for_N<std::tuple_size_v<decltype(this_tuple)>>([&](auto vi) {
    //             auto& vec            = Super::get_vec(std::get<vi>(this_tuple));
    //             auto const& that_vec = std::get<vi>(that_tuple);
    //             for (std::size_t i = 0; i < src.size(); ++i)
    //                 vec.emplace_back(that_vec[i]);
    //         });
    //     }


    //     template<typename That, auto S = storage_mode,
    //              typename = std::enable_if_t<S == StorageMode::VECTOR
    //                                          and That::layout_mode == LayoutMode::SoA>>
    //     void emplace_back(That const& src, std::size_t const& idx)
    //     {
    //         auto this_tuple = as_tuple();
    //         auto that_tuple = src.as_tuple();
    //         for_N<std::tuple_size_v<decltype(this_tuple)>>([&](auto vi) {
    //             Super::get_vec(std::get<vi>(this_tuple)).emplace_back(std::get<vi>(that_tuple)[idx]);
    //         });
    //     }

    //     template<typename... Args>
    //     auto emplace_back(Args const&... args)
    //     {
    //         auto arg_tuple = std::forward_as_tuple(args...);

    //         if constexpr (std::tuple_size_v<decltype(arg_tuple)> == 5)
    //         {
    //             auto this_tuple = as_tuple();
    //             for_N<std::tuple_size_v<decltype(arg_tuple)>>([&](auto ic) {
    //                 auto constexpr i = ic();
    //                 Super::get_vec(std::get<i>(this_tuple)).emplace_back(std::get<i>(arg_tuple));
    //             });
    //         }

    //         else
    //             throw std::runtime_error("NO IMPL!");

    //         return end() - 1;
    //     }



    template<auto S = storage_mode, typename = std::enable_if_t<S == StorageMode::VECTOR>>
    void reserve(std::size_t const& size)
    {
        if (size > capacity())
            damn::core::MemoryMonitoring::LOG(__PRETTY_FUNCTION__);

        std::apply([&](auto&... container) { ((container.reserve(size)), ...); }, as_tuple());
    }

    template<typename Src>
    void append(Src const& src, std::size_t const start, std::size_t const size)
    {
        reserve(this->size() + size);
        for (std::size_t i = 0; i < size; ++i)
            emplace_back(src[i + start]);
    }


    void swap(This& that)
    {
        auto this_tuple = as_tuple();
        auto that_tuple = that.as_tuple();
        mkn::kul::for_N<std::tuple_size_v<decltype(this_tuple)>>(
            [&](auto i) { std::get<i>(this_tuple).swap(std::get<i>(that_tuple)); });
    }

    void swap(std::size_t const& a, std::size_t const& b)
    {
        if (a == b)
            return;

        std::apply([&](auto&... v) { (std::swap(v[a], v[b]), ...); }, as_tuple());
    }




    template<auto S = storage_mode, typename = std::enable_if_t<S == StorageMode::VECTOR>>
    void erase(iterator_impl<This*> first, iterator_impl<This*> last)
    {
        std::apply(
            [&](auto&... container) {
                ((container.erase(container.begin() + first.curr_pos,
                                  container.begin() + last.curr_pos)),
                 ...);
            },
            as_tuple());
    }

    template<auto S = storage_mode, typename = std::enable_if_t<S == StorageMode::VECTOR>>
    std::size_t capacity() const
    {
        return weight_.capacity(); // they're all the same
    }


    auto copy(std::size_t i) const DAMN_ALL
    {
        return Particle<dimension>{weight_[i],
                                   mkn::kul::for_N<dimension, mkn::kul::for_N_R_mode::make_array>(
                                       [&](auto d) { return iCell_[d][i]; }),
                                   mkn::kul::for_N<dimension, mkn::kul::for_N_R_mode::make_array>(
                                       [&](auto d) -> auto& { return delta_[d][i]; }),
                                   mkn::kul::for_N<3, mkn::kul::for_N_R_mode::make_array>(
                                       [&](auto d) -> auto& { return v_[d][i]; })};
    }


    auto back() { return (*this)[size() - 1]; }
    auto front() { return (*this)[0]; }


    // bytes of one particle: one element of each component container
    auto constexpr static size_of_particle()
    {
        using Tuple = std::decay_t<decltype(std::declval<This&>().as_tuple())>;
        return []<std::size_t... I>(std::index_sequence<I...>) {
            return (
                sizeof(std::decay_t<decltype(std::declval<std::tuple_element_t<I, Tuple>>()[0])>)
                + ...);
        }(std::make_index_sequence<std::tuple_size_v<Tuple>>{});
    }


    void check() const {}

    void assign(std::size_t const& src, std::size_t const& dst) DAMN_ALL
    {
        std::apply([&](auto&... v) { ((v[dst] = v[src]), ...); }, as_tuple());
    }
    void assign(SIZE_T const& src, std::size_t const& dst) DAMN_ALL
    {
        std::apply([&](auto&... v) { ((v[dst] = v[src]), ...); }, as_tuple());
    }

    void assign(Particle<dimension> const& src, std::size_t const& dst) DAMN_ALL
    {
        weight_[dst] = src.weight();
        mkn::kul::for_N<dimension>([&](auto d) {
            iCell_[d][dst] = src.iCell()[d];
            delta_[d][dst] = src.delta()[d];
        });
        mkn::kul::for_N<3>([&](auto d) { v_[d][dst] = src.v()[d]; });
    }

    template<typename Particle_t>
    void assign(Particle_t const& src, std::size_t const& dst) DAMN_ALL
    {
        auto this_tuple = as_tuple();
        mkn::kul::for_N<std::tuple_size_v<decltype(this_tuple)>>(
            [&](auto i) { std::get<i>(this_tuple)[dst] = std::get<i>(*src); });
    }

    template<typename _Particles>
    void assign(_Particles const& src, std::size_t const& idx,
                std::size_t const& dst) DAMN_ALL
    {
        auto this_tuple = as_tuple();
        auto that_tuple = src.as_tuple();
        mkn::kul::for_N<std::tuple_size_v<decltype(this_tuple)>>(
            [&](auto vi) { std::get<vi>(this_tuple)[dst] = std::get<vi>(that_tuple)[idx]; });
    }

#if DAMN_HAVE_THRUST // needs thrust or no compile on non-const access
    auto operator[](std::size_t const& s) DAMN_ALL { return SoAZipParticle(*this, s); }
#endif

    auto operator[](std::size_t const& s) const DAMN_ALL
    {
        return DAMN_WITH_THRUST(SoAZipConstParticle(*this, s));
        // else
        DAMN_WITH_THRUST_ELSE(copy(s));
    }
};


template<std::size_t dim, auto alloc_mode = damn::AllocatorMode::CPU>
using SoAVectorParticles = SoAParticles<SoAVector<dim, alloc_mode>>;

// a view of const SoA particles, columns T const*
template<std::size_t dim, auto alloc_mode = damn::AllocatorMode::CPU>
using SoAConstSpanParticles = SoAParticles<SoASpan<dim, alloc_mode, /*const*/ 1>>;

template<std::size_t dim, std::size_t size>
using SoAArrayParticles = SoAParticles<SoAArray<dim, size>>;


#if DAMN_HAVE_THRUST
template<typename OuterSuper>
template<typename T>
struct SoAParticles<OuterSuper>::iterator_impl
{
    auto static constexpr dimension = OuterSuper::dimension;
    // T is the array, or a pointer to it: const if what it points to is
    auto static constexpr is_const
        = std::is_const_v<std::remove_pointer_t<std::remove_reference_t<T>>>;
    auto static constexpr is_soa = true;

    using outer_type        = std::decay_t<T>;
    using difference_type   = std::size_t;
    using iterator_category = std::forward_iterator_tag;
    using Particle_t = typename SoAZipParticle_t<SoAParticles<OuterSuper>, is_const>::value_type;
    using value_type = Particle_t;
    using pointer    = Particle_t*;
    using reference  = Particle_t&;


    iterator_impl(T& particles_, std::size_t const& s = 0) DAMN_ALL
        : particles{particles_},
          curr_pos{s},
          particle{mkn::kul::deref(particles), curr_pos}
    {
    }
    iterator_impl(iterator_impl&& that)      = default;
    iterator_impl(iterator_impl const& that) = default;

    auto& set()
    {
        // DAMN_LOG_LINE_SS(particle.fdelta()[0]);
        if (curr_pos != mkn::kul::deref(particles).size())
            particle.set(particle_zip_iterator(mkn::kul::deref(particles), curr_pos));
        // DAMN_LOG_LINE_SS(particle.fdelta()[0]);
        return *this;
    }

    auto& operator++()
    {
        ++curr_pos;
        return set();
    }
    auto operator++(int)
    {
        auto copy = *this;
        ++(*this);
        return copy;
    }

    auto& operator+=(std::int64_t i) DAMN_ALL
    {
        curr_pos += i;
        return set();
    }


    auto& operator--()
    {
        --curr_pos;
        return set();
    }

    // auto operator+(std::size_t i) const;

    auto operator+(std::int64_t i) const DAMN_ALL
    {
        auto copy = *this;
        copy += i;
        return copy;
    }
    auto operator-(std::int64_t i) const
    {
        auto copy = *this;
        copy -= i;
        return copy;
    }

    auto& operator=(iterator_impl const& that)
    {
        curr_pos = that.curr_pos;
        return this->set();
    }
    auto& operator=(iterator_impl&& that)
    {
        curr_pos = that.curr_pos;
        return this->set();
    }

    auto operator==(iterator_impl const& that) const { return curr_pos == that.curr_pos; }
    auto operator!=(iterator_impl const& that) const { return curr_pos != that.curr_pos; }

    // auto operator==(iterator_impl const& that) const { return curr_pos == that.curr_pos; }
    // auto operator!=(iterator_impl const& that) const { return curr_pos != that.curr_pos; }
    // auto operator<(iterator_impl const& that) const { return curr_pos < that.curr_pos; }
    // auto operator-(iterator_impl const& that) { return curr_pos - that.curr_pos; }
    // auto& operator()() { return deref(particles); }
    // auto& operator()() const { return deref(particles); }
    auto& operator*() DAMN_ALL { return *this; }
    auto& operator*() const DAMN_ALL { return *this; }

    // auto idx() const { return curr_pos; }



    auto copy() const DAMN_ALL { return mkn::kul::deref(particles).copy(curr_pos); }

    T particles;
    std::size_t curr_pos = 0;

    auto& weight() DAMN_ALL { return particle.weight(); }
    auto& weight() const DAMN_ALL { return particle.weight(); }
    // auto& iCell() DAMN_ALL { return deref(particles).iCell_[curr_pos]; }

    decltype(auto) iCell() const DAMN_ALL { return particle.iCell(); } // const copy

    // auto& delta() DAMN_ALL { return deref(particles).delta_[curr_pos]; }
    auto delta() const DAMN_ALL { return particle.fdelta(); }
    // auto& v() DAMN_ALL { return deref(particles).v_[curr_pos]; }
    auto v() const DAMN_ALL { return particle.fv(); }

    Particle_t particle;
    // auto particle() const { return particle_zip_iterator(deref(particles), curr_pos); }
};
#endif // DAMN_HAVE_THRUST



} // namespace plamn::core


namespace plamn::core
{


template<typename Super>
SoAParticles<Super>::SoAParticles(SoAParticles<Super>::iterator start,
                                  SoAParticles<Super>::iterator end)
    : Super{std::distance(start, end)}
{
    std::copy(start, end, this->begin());
}

} // namespace plamn::core




#endif /* PLAMN_CORE_DATA_PARTICLES_PARTICLES_SOA_HPP */
