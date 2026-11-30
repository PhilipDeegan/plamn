#ifndef PLAMN_CORE_DATA_PARTICLES_STORAGE_AOS_HPP
#define PLAMN_CORE_DATA_PARTICLES_STORAGE_AOS_HPP

#include "damn/core/def/damn_config.hpp"
#include "damn/core/vector.hpp"
#include "damn/core/memory/span.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/sys/monitoring.hpp"
#include "mkn/kul/meta.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "damn/core/memory/allocators.hpp"

#include <vector>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <type_traits>

namespace plamn::core
{


template<auto opts>
class AoSSpan
{
    using This = AoSSpan<opts>;

public:
    auto static constexpr dimension    = opts.dim;
    auto static constexpr alloc_mode   = opts.alloc_mode;
    auto static constexpr storage_mode = StorageMode::SPAN;
    using Particle_t                   = ParticleDefaults<opts.dim>::Particle_t;

    AoSSpan() = default;

    template<typename Container>
    AoSSpan(Container& container)
        : particles_{container.data(), container.size()}
    {
    }

    template<typename Container>
    AoSSpan(Container& container, std::size_t const& beg, std::size_t const& siz)
        : particles_{container.data() + beg, siz}
    {
    }
    template<typename Container>
    AoSSpan(Container& array, std::size_t const& siz)
        : AoSSpan{array, 0, siz}
    {
    }


    auto size() DAMN_ALL { return particles_.size(); }
    void clear() DAMN_ALL { particles_.s = 0; }
    void resize(std::size_t const& s) // potential out of bounds - so be careful!
    {
        particles_.s = s;
    }

    auto& operator[](std::size_t i) const DAMN_ALL { return particles_[i]; }
    auto& operator[](std::size_t i) DAMN_ALL { return particles_[i]; }


    auto data() const DAMN_ALL { return particles_.data(); }
    auto data() DAMN_ALL { return particles_.data(); }

    void pop_back() DAMN_ALL { --particles_.s; }

    auto size_address() DAMN_ALL { return &particles_.s; }


    template<typename Particles_t>
    void reset(Particles_t& particles)
    {
        particles_.ptr = particles.data();
        particles_.s   = particles.size();
    }


    damn::core::Span<Particle_t> particles_;
};


template<auto opts>
class AoSVector
{
    using This = AoSVector<opts>;


    template<typename Iterator>
    auto check_distance_size_t(Iterator const& start, Iterator const& end)
    {
        auto dist = std::distance(start, end);
        if (dist < 0)
            throw std::runtime_error("Error, number must be postive");
        return static_cast<std::size_t>(dist);
    }

public:
    auto static constexpr storage_mode = StorageMode::VECTOR;
    auto static constexpr alloc_mode   = opts.alloc_mode;
    auto static constexpr dimension    = opts.dim;

    using Particle_t = ParticleDefaults<opts.dim>::Particle_t;
    using value_type = Particle_t;
    // device particles not constructed (kernels write them)
    using container_type
        = damn::Vector<Particle_t,
                       damn::AllocationSpec{alloc_mode, alloc_mode == damn::AllocatorMode::CPU}>;


    AoSVector(AoSVector&& that)
        : particles_(std::move(that.particles_))
    {
    }

    AoSVector(AoSVector const& from)            = default;
    AoSVector& operator=(AoSVector&& from)      = default;
    AoSVector& operator=(AoSVector const& from) = default;

    AoSVector(std::size_t size = 0)
        : particles_(size)
    {
    }

    template<typename Particle_t>
    AoSVector(std::size_t size, Particle_t const& particle)
        : particles_(size, particle)
    {
    }

    template<typename Iterator>
    AoSVector(Iterator start, Iterator end)
        : AoSVector{check_distance_size_t(start, end)}
    {
        std::copy(start, end, particles_.begin());
    }


    auto size() const { return particles_.size(); }
    auto capacity() const { return particles_.capacity(); }
    void clear() { particles_.clear(); }
    void reserve(std::size_t newSize)
    {
        if (newSize > particles_.capacity())
            damn::core::MemoryMonitoring::LOG(__PRETTY_FUNCTION__);
        particles_.reserve(newSize);
    }
    void resize(std::size_t newSize) { particles_.resize(newSize); }
    // void shrink_to_fit() { particles_.shrink_to_fit(); }


    template<auto type>
    void on_moved()
    {
    }

    template<auto type>
    void on_appended()
    {
    }


    auto& operator[](std::size_t i) const DAMN_ALL { return particles_.data()[i]; }
    auto& operator[](std::size_t i) DAMN_ALL { return particles_.data()[i]; }
    bool operator==(This const& that) const { return (this->particles_ == that.particles_); }


    void pop_back() { particles_.pop_back(); }

    auto back() { return particles_.back(); }
    auto front() { return particles_.front(); }

    template<typename Iterator>
    auto erase(Iterator first, Iterator last)
    {
        // the cellmap keeps the erased indexes: erased particles left for cells outside the
        //  patch, never looked up. Only the map's size no longer equals the array's
        return particles_.erase(particles_.begin() + first.curr_pos,
                                particles_.begin() + last.curr_pos);
    }

    Particle_t& emplace_back() { return particles_.constructing().emplace_back(); }

    Particle_t& emplace_back(Particle_t&& p)
    {
        return particles_.emplace_back(std::forward<Particle_t>(p));
    }

    Particle_t& emplace_back(Particle_t const& p) { return particles_.emplace_back(p); }

    template<typename Src>
    auto& emplace_back(Src const& src, std::size_t const& idx)
    {
        return emplace_back(src[idx]);
    }

    void emplace_back(This const& src)
    {
        for (auto const& p : src.particles_)
            emplace_back(p);
    }

    template<typename... Args>
    Particle_t& emplace_back(double const& weight, Args const&... args)
    {
        return particles_.emplace_back(weight, args...);
    }
    template<typename... Args>
    Particle_t& emplace_back(double const& weight, Args&&... args)
    {
        return particles_.emplace_back(weight, args...);
    }
    template<typename... Args>
    Particle_t& emplace_back(Args&&... args)
    {
        return particles_.emplace_back(args...);
    }


    template<typename Src>
    void append(Src const& src, std::size_t const start, std::size_t const siz)
    {
        reserve(size() + siz);

        for (std::size_t i = 0; i < siz; ++i)
            emplace_back(src[i + start]);
    }

    void push_back(Particle_t const& p) { particles_.push_back(p); }
    void push_back(Particle_t&& p) { particles_.push_back(std::forward<Particle_t>(p)); }

    auto data() const DAMN_ALL { return particles_.data(); }
    auto data() DAMN_ALL { return particles_.data(); }

protected:
    container_type particles_;
};


template<template<auto> typename Super_, auto opts>
struct AoSParticles : public Super_<opts>
{
    using Super      = Super_<opts>;
    using This       = AoSParticles;
    using Particle_t = typename Super::Particle_t;

    auto static constexpr dimension    = Super::dimension;
    auto static constexpr layout_mode  = LayoutMode::AoS;
    auto static constexpr alloc_mode   = Super::alloc_mode;
    auto static constexpr storage_mode = Super::storage_mode;
    auto static constexpr size_of_particle() { return sizeof(Particle_t); }

    using Span_t = AoSParticles<AoSSpan, opts>;

    // template<auto>
    // friend struct AoSParticles; //<AoSSpan<dimension, alloc_mode>>;

    // template<std::size_t size>

    using Super::particles_;


    AoSParticles(AoSParticles&& that) DAMN_ALL : Super{std::forward<AoSParticles>(that)} {}
    AoSParticles(AoSParticles const&) DAMN_ALL       = default;
    AoSParticles& operator=(AoSParticles&&) DAMN_ALL = default;
    AoSParticles& operator=(AoSParticles const&)     = default;

    template<typename... Args>
    AoSParticles(Args&&... args)
        requires(self_excluding_constructible<This, Super, Args...>())
    DAMN_ALL : Super{std::forward<Args>(args)...}
    {
    }


    template<typename T>
    struct iterator_impl;

    // void erase(auto const& box)
    //     requires(storage_mode == StorageMode::VECTOR)
    // {
    //     Super::erase(box);
    // }

    template<auto S = storage_mode, typename = std::enable_if_t<S == StorageMode::VECTOR>>
    auto erase(iterator_impl<This*> a, iterator_impl<This*> b)
    {
        return Super::erase(a, b);
    }

    template<typename T, typename... Args>
    auto static it(T* t, Args&&... args) DAMN_ALL
    {
        // static_assert(storage_mode == StorageMode::SPAN);

        if constexpr (storage_mode == StorageMode::SPAN)
            return iterator_impl<T>{*t, args...};
        else
            return iterator_impl<T*>{t, args...};
    }
    auto begin() const DAMN_ALL { return it(this); }
    auto begin() DAMN_ALL { return it(this); }
    auto end() const DAMN_ALL { return it(this, size()); }
    auto end() DAMN_ALL { return it(this, size()); }

    auto copy(std::size_t const i) const DAMN_ALL { return particles_[i]; }


    auto data() const DAMN_ALL { return particles_.data(); }
    auto data() DAMN_ALL { return particles_.data(); }


    template<auto S = storage_mode, typename = std::enable_if_t<S == StorageMode::VECTOR>>
    auto capacity() const
    {
        return particles_.capacity();
    }
    auto size() const DAMN_ALL { return particles_.size(); }

    template<typename IndexRange, typename Predicate>
    auto partition(IndexRange&& range, Predicate&& pred)
    {
        return std::partition(range.begin(), range.end(), pred);
    }

    template<auto S = storage_mode, typename = std::enable_if_t<S == StorageMode::VECTOR>>
    auto& vector()
    {
        return particles_;
    }
    template<auto S = storage_mode, typename = std::enable_if_t<S == StorageMode::VECTOR>>
    auto& vector() const
    {
        return particles_;
    }

    // does not swap cellmap
    void swap(This& that) { std::swap(this->particles_, that.particles_); }
    void swap(std::size_t const& a, std::size_t const& b)
    {
        if (a == b)
            return;

        std::swap(particles_[a], particles_[b]);
    }


    void check() const {}

    template<typename _Particles>
    void assign(_Particles const& src, std::size_t const& idx, std::size_t const& dst) DAMN_ALL
    {
        particles_[dst] = src[idx];
        // if constexpr (layout_mode == LayoutMode::AoSMapped)
        // {
        //     this->cellmap_assign();
        // }
    }

    void assign(Particle_t const& src, std::size_t const& dst) DAMN_ALL { particles_[dst] = src; }

    void assign(std::size_t const& src, std::size_t const& dst) DAMN_ALL
    {
        particles_[dst] = particles_[src];
        // assign(particles_[src], dst);
        // if constexpr (layout_mode == LayoutMode::AoSMapped)
        // {
        //     //
        // }
    }

    auto nbr_particles_in(damn::core::Box<int, dimension> const /*box*/) const
    {
        throw std::runtime_error("finish this");

        return 10;
    }
};


template<template<auto> typename Super, auto opts>
template<typename T>
struct AoSParticles<Super, opts>::iterator_impl
{
    auto static constexpr dimension = opts.dim;

    using outer_type        = std::decay_t<T>;
    using difference_type   = std::ptrdiff_t;
    using iterator_category = std::forward_iterator_tag;
    using Particle_t        = Super::Particle_t;
    using value_type        = Particle_t;
    using pointer           = Particle_t*;
    using reference         = Particle_t&;


    iterator_impl() DAMN_ALL = default;
    iterator_impl(T& particles_, std::size_t const s = 0) DAMN_ALL : particles{particles_},
                                                                     curr_pos{s}
    {
    }
    iterator_impl(iterator_impl&& that) DAMN_ALL      = default;
    iterator_impl(iterator_impl const& that) DAMN_ALL = default;

    iterator_impl& operator=(iterator_impl&& that)      = default;
    iterator_impl& operator=(iterator_impl const& that) = default;


    auto& operator++()
    {
        ++curr_pos;
        return *this;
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
        return *this;
    }


    auto& operator--() DAMN_ALL
    {
        --curr_pos;
        return *this;
    }
    auto operator+(std::int64_t i) const DAMN_ALL
    {
        auto copy = *this;
        copy.curr_pos += i;
        return copy;
    }
    auto operator-(std::int64_t i) const
    {
        auto copy = *this;
        copy.curr_pos -= i;
        return copy;
    }


    auto operator==(iterator_impl const& that) const { return curr_pos == that.curr_pos; }
    auto operator!=(iterator_impl const& that) const { return curr_pos != that.curr_pos; }
    auto operator<(iterator_impl const& that) const { return curr_pos < that.curr_pos; }
    auto operator-(iterator_impl const& that) const
    {
        return static_cast<difference_type>(curr_pos) - static_cast<difference_type>(that.curr_pos);
    }

    auto& weight() DAMN_ALL { return mkn::kul::deref(particles)[curr_pos].weight(); }
    auto& weight() const DAMN_ALL { return mkn::kul::deref(particles)[curr_pos].weight(); }

    auto& iCell() DAMN_ALL { return mkn::kul::deref(particles)[curr_pos].iCell(); }
    auto& iCell() const DAMN_ALL { return mkn::kul::deref(particles)[curr_pos].iCell(); }

    auto& delta() DAMN_ALL { return mkn::kul::deref(particles)[curr_pos].delta(); }
    auto& delta() const DAMN_ALL { return mkn::kul::deref(particles)[curr_pos].delta(); }

    auto& v() DAMN_ALL { return mkn::kul::deref(particles)[curr_pos].v(); }
    auto& v() const DAMN_ALL { return mkn::kul::deref(particles)[curr_pos].v(); }

    auto& operator*() DAMN_ALL
    {
        // DAMN_ASSERT(curr_pos < particles->size());
        return mkn::kul::deref(particles)[curr_pos];
    }
    auto& operator*() const DAMN_ALL
    {
        // DAMN_ASSERT(curr_pos < particles->size());
        return mkn::kul::deref(particles)[curr_pos];
    }

    auto& operator[](std::size_t const i) DAMN_ALL
    {
        return mkn::kul::deref(particles)[curr_pos + i];
    }
    auto& operator[](std::size_t const i) const DAMN_ALL
    {
        return mkn::kul::deref(particles)[curr_pos + i];
    }

    auto copy() const DAMN_ALL { return mkn::kul::deref(particles)[curr_pos]; }

    T particles{};
    std::size_t curr_pos = 0;
};


} // namespace plamn::core


#endif /* PLAMN_CORE_DATA_PARTICLES_STORAGE_AOS_HPP */
