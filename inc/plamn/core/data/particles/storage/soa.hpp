#ifndef PLAMN_CORE_DATA_PARTICLES_STORAGE_SOA_HPP
#define PLAMN_CORE_DATA_PARTICLES_STORAGE_SOA_HPP

#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/data/particles/storage/soa/zip.hpp" // IWYU pragma: keep

#include "damn/core/def/damn_config.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/span.hpp"
#include "damn/core/sys/monitoring.hpp"
#include "damn/core/vector.hpp"

#include "mkn/kul/for.hpp"
#include "mkn/kul/tuple.hpp"

#if defined(MKN_WITH_MKN_AVX) // the arrays' alignment
#include "mkn/avx/def.hpp"
#endif

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace plamn::core
{
// a chunked array's iCell_: the cell is its chunk's (doc/core/data/particles/mutators/chunked.md)
struct NoCells
{
};

template<std::size_t dim>
static auto soa_as_tuple(auto& v)
    requires(std::is_same_v<std::remove_cvref_t<decltype(v.iCell_)>, NoCells>)
{
    auto tup = std::tuple_cat(std::forward_as_tuple(v.weight_),
                              mkn::kul::for_N<dim, mkn::kul::for_N_R_mode::forward_tuple>(
                                  [&](auto i) -> auto& { return v.delta_[i]; }),
                              mkn::kul::for_N<3, mkn::kul::for_N_R_mode::forward_tuple>(
                                  [&](auto i) -> auto& { return v.v_[i]; }) //
    );
    static_assert(std::tuple_size_v<decltype(tup)> == 1 + dim + 3);
    return tup;
}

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


template<std::size_t dim, typename Column, bool cells = true, ParticleSpec spec_ = {}>
struct SoAColumns
{
    auto static constexpr dimension = dim;
    auto static constexpr spec      = spec_; // the components' encodings: particle_spec.hpp

    using delta_t = component_t<spec.delta>;
    using v_t     = component_t<spec.v>;

    template<typename T>
    using column_t = typename Column::template type<T>;

    template<typename T>
    static constexpr std::size_t align = std::max(Column::align, alignof(T));

    auto as_tuple() DAMN_ALL { return soa_as_tuple<dim>(*this); }
    auto as_tuple() const DAMN_ALL { return soa_as_tuple<dim>(*this); }

    alignas(align<column_t<double>>) column_t<double> weight_;
    [[no_unique_address]] alignas(align<column_t<int>>)
        std::conditional_t<cells, std::array<column_t<int>, dim>, NoCells> iCell_;
    alignas(align<column_t<delta_t>>) std::array<column_t<delta_t>, dim> delta_;
    alignas(align<column_t<v_t>>) std::array<column_t<v_t>, 3> v_;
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
    void free(); // empty, every column's memory released

    // damn::resize_columns: past the capacity half as much again (appends grow a little each
    //  step), the columns' regrow copies queued before any old buffer is freed: one wait
    void resize(std::size_t const& size);

    template<auto type>
    void on_appended()
    {
    }
};


template<std::size_t dim, auto alloc_mode, auto _const_ = 0, bool cells = true,
         ParticleSpec spec = {}>
using SoASpan = ColumnsSpan<SoAColumns<dim, SpanColumn<_const_>, cells, spec>, alloc_mode>;

template<std::size_t dim, auto alloc_mode, bool cells = true, ParticleSpec spec = {}>
using SoAVector = ColumnsVector<SoAColumns<dim, VectorColumn<alloc_mode>, cells, spec>, alloc_mode>;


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

    auto operator[](std::size_t const& s) DAMN_ALL { return SoAZipParticle(*this, s); }
    auto operator[](std::size_t const& s) const DAMN_ALL { return SoAZipConstParticle(*this, s); }
};
} // namespace plamn::core


namespace plamn::core::detail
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
    mkn::kul::for_N<dim>([&](auto vi) { store_delta(columns.delta_[vi][dst], delta[vi]); });
    mkn::kul::for_N<3>([&](auto vi) { columns.v_[vi][dst] = v[vi]; });
}
} // namespace plamn::core::detail


namespace plamn::core
{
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
void ColumnsVector<Columns, alloc_mode_>::free()
{
    mkn::kul::apply(this->as_tuple(),
                    [](auto& column) { column = std::remove_cvref_t<decltype(column)>{}; });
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
    assign(src.copy(idx), dst);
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
public:
    using Super                        = Super_;
    using This                         = SoAParticles<Super>;
    auto static constexpr dimension    = Super::dimension;
    auto static constexpr alloc_mode   = Super::alloc_mode;
    auto static constexpr layout_mode  = LayoutMode::SoA;
    auto static constexpr storage_mode = Super::storage_mode;

    using SIZE_T = damn::core::default_span_size_t;
    using Super::size;

    using Span_t
        = SoAParticles<SoASpan<dimension, alloc_mode, /*const*/ 0, /*cells=*/true, Super::spec>>;
    friend class SoAParticles<
        SoASpan<dimension, alloc_mode, /*const*/ 0, /*cells=*/true, Super::spec>>;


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

    SoAParticles(This const& that)    = default;
    SoAParticles(This&& that)         = default;
    This& operator=(This&& that)      = default;
    This& operator=(This const& that) = default;


    auto& weight() DAMN_ALL { return weight_; }
    auto& iCell() DAMN_ALL { return iCell_; }
    auto& delta() DAMN_ALL { return delta_; }
    auto& v() DAMN_ALL { return v_; }

    auto& weight() const DAMN_ALL { return weight_; }
    auto& iCell() const DAMN_ALL { return iCell_; }
    auto& delta() const DAMN_ALL { return delta_; }
    auto& v() const DAMN_ALL { return v_; }


    auto as_tuple() DAMN_ALL { return soa_as_tuple<dimension>(*this); }
    auto as_tuple() const DAMN_ALL { return soa_as_tuple<dimension>(*this); }


    template<typename Particle_t, auto S = storage_mode,
             typename = std::enable_if_t<S == StorageMode::VECTOR>>
    void push_back(Particle_t const& particle)
    {
        // copied first: particle may be a view into these columns, which growing invalidates
        auto const weight = particle.weight();
        auto const cell   = particle.iCell();
        auto const delta  = particle.delta();
        auto const v      = particle.v();
        this->weight_.push_back(weight);
        mkn::kul::for_N<dimension, mkn::kul::for_N_R_mode::forward_tuple>(
            [&](auto i) { this->iCell_[i].push_back(cell[i]); });
        mkn::kul::for_N<dimension, mkn::kul::for_N_R_mode::forward_tuple>(
            [&](auto i) { this->delta_[i].push_back(delta[i]); });
        mkn::kul::for_N<3, mkn::kul::for_N_R_mode::forward_tuple>(
            [&](auto i) { this->v_[i].push_back(v[i]); });
    }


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
            store_delta(delta_[d][dst], src.delta()[d]);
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
    void assign(_Particles const& src, std::size_t const& idx, std::size_t const& dst) DAMN_ALL
    {
        auto this_tuple = as_tuple();
        auto that_tuple = src.as_tuple();
        mkn::kul::for_N<std::tuple_size_v<decltype(this_tuple)>>(
            [&](auto vi) { std::get<vi>(this_tuple)[dst] = std::get<vi>(that_tuple)[idx]; });
    }

    auto operator[](std::size_t const& s) DAMN_ALL { return SoAZipParticle(*this, s); }
    auto operator[](std::size_t const& s) const DAMN_ALL { return SoAZipConstParticle(*this, s); }
};


template<std::size_t dim, auto alloc_mode = damn::AllocatorMode::CPU, ParticleSpec spec = {}>
using SoAVectorParticles = SoAParticles<SoAVector<dim, alloc_mode, /*cells=*/true, spec>>;

// a view of const SoA particles, columns T const*
template<std::size_t dim, auto alloc_mode = damn::AllocatorMode::CPU, ParticleSpec spec = {}>
using SoAConstSpanParticles
    = SoAParticles<SoASpan<dim, alloc_mode, /*const*/ 1, /*cells=*/true, spec>>;

template<std::size_t dim, std::size_t size>
using SoAArrayParticles = SoAParticles<SoAArray<dim, size>>;
} // namespace plamn::core


#endif /* PLAMN_CORE_DATA_PARTICLES_STORAGE_SOA_HPP */
