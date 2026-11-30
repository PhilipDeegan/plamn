#ifndef PLAMN_CORE_DATA_PARTICLES_MUTATORS_MAPPED_HPP
#define PLAMN_CORE_DATA_PARTICLES_MUTATORS_MAPPED_HPP

// AoSMapped: AoS with a cell map beside it (each cell's particle indexes)

#include "plamn/core/data/particles/storage/aos.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/logger.hpp"
#include "mkn/kul/assert.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/data/particles/mutators/mapped/cellmap.hpp"
#include "plamn/core/data/particles/particles_def.hpp"

#include <cstddef>
#include <utility>
#include <format>

namespace plamn::core
{

template<auto opts>
class AoSMappedSpan : public AoSSpan<opts>
{
    using box_t     = damn::core::Box<int, opts.dim>;
    using CellMap_t = CellMap<CellMapOptions{opts.dim, opts.alloc_mode, StorageMode::SPAN}>;

public:
    using Super = AoSSpan<opts>;

    AoSMappedSpan() = default;

    template<typename Particles_t>
    AoSMappedSpan(Particles_t& particles)
        : Super{particles}
        , box_{particles.box()}
        , cellMap_{particles.cellMap_}
    {
    }

    // a tile's span re-pointed at its storage (mutators/tiled.hpp): the map too
    template<typename Particles_t>
    void reset(Particles_t& particles)
    {
        Super::reset(particles);
        box_     = particles.box();
        cellMap_ = CellMap_t{particles.cellMap_};
    }


    // auto map_size_address() DAMN_ALL { return &particles_.s; }

    box_t box_;
    CellMap_t cellMap_;
};


template<auto opts>
class AoSMappedVector : public AoSVector<opts>
{
    using box_t     = damn::core::Box<int, opts.dim>;
    using CellMap_t = CellMap<CellMapOptions{opts.dim, opts.alloc_mode, StorageMode::VECTOR}>;

public:
    using Super = AoSVector<opts>;
    using Super::erase;

protected:
    using container_type = Super::container_type;
    using iterator_type  = container_type::iterator;

public:
    AoSMappedVector(box_t const& box = {}, auto&&... args)
        : Super(args...) // parens: e.g. an int particle count
        , box_{box}
        , cellMap_{damn::core::grow(box_, 1)} // safe outer shell == +1
    {
    }

    void erase(box_t const& box) { cellMap_.erase(this->particles_, box); }

    auto& map() { return cellMap_; }

protected:
    box_t box_;
    mutable CellMap_t cellMap_;
};


template<template<auto> typename Super_, auto opts>
class AoSMappedParticles : public AoSParticles<Super_, opts>
{
    using Super = AoSParticles<Super_, opts>;
    using This  = AoSMappedParticles; //<Super>;

    using Super2 = Super::Super;

    template<template<auto> typename, auto>
    friend class AoSMappedParticles;


public:
    auto static constexpr dimension    = Super::dimension;
    auto static constexpr storage_mode = Super::storage_mode;

    using Particle_t = Super::Particle_t;
    using box_t      = damn::core::Box<int, dimension>;

    // template<std::size_t size>
    //  using array_type = typename Super::template array_type<size>;

    using Super::particles_;
    using Super2::box_;
    using Super2::cellMap_;


    // AoSMappedParticles(std::size_t size) // TORM?
    //     : Super_(size)
    //     , box_{}
    //     , cellMap_{box_}
    // {
    // }

    // template<typename Particle_t>
    // AoSMappedParticles(std::size_t size, Particle_t const& from)
    //     : Super_(size, from)
    //     , box_{}
    //     , cellMap_{box_}
    // {
    // }

    AoSMappedParticles(box_t box = {}, std::size_t size = 0)
        requires(storage_mode == StorageMode::VECTOR)
        : Super(box, size)
    {
    }

    // a tile's span before it is pointed at its storage (mutators/tiled.hpp)
    AoSMappedParticles()
        requires(storage_mode == StorageMode::SPAN)
    = default;

    template<typename Particle_t>
    AoSMappedParticles(box_t box, std::size_t size, Particle_t const& from)
        : Super(box, size, from)
    // , cellMap_{box_}
    {
        DAMN_ASSERT(box_.size() > 0);
    }


    template<typename... Args>
    AoSMappedParticles(Args&&... args)
        requires(self_excluding_constructible<This, Super, Args...>())
    DAMN_ALL : Super{std::forward<Args>(args)...}
    {
    }

    AoSMappedParticles(AoSMappedParticles const&)            = default;
    AoSMappedParticles(AoSMappedParticles&&)                 = default;
    AoSMappedParticles& operator=(AoSMappedParticles&&)      = default;
    AoSMappedParticles& operator=(AoSMappedParticles const&) = default;




    void clear()
    {
        Super::clear();
        cellMap_.clear();
    }


    void erase(box_t const& box)
        requires(storage_mode == StorageMode::VECTOR)
    {
        Super::Super::erase(box);
    }


    template<typename IndexRange>
    auto erase(IndexRange range)
    {
        cellMap_.erase(range);
    }


    // template<typename IndexRange>
    // auto erase(IndexRange& range)
    // {
    //     cellMap_.erase(particles_, range);
    // }
    // template<typename IndexRange>
    // auto erase(IndexRange&& range)
    // {
    //     // TODO move ctor for range?
    //     cellMap_.erase(std::forward<IndexRange>(range));
    // }

    template<typename It>
    auto erase(It a, It b)
    {
        return Super::erase(a, b);
    }


    auto& emplace_back()
    {
        auto& part = Super::emplace_back();
        cellMap_.add(particles_, particles_.size() - 1);
        return part;
    }

    auto& emplace_back(This const& src, std::size_t const& idx)
    {
        auto& part = Super::emplace_back(src, idx);
        cellMap_.add(particles_, particles_.size() - 1);
        return part;
    }

    auto& emplace_back(Particle_t&& p)
    {
        auto& part = Super::emplace_back(std::forward<Particle_t>(p));
        cellMap_.add(particles_, particles_.size() - 1);
        return part;
    }

    auto& emplace_back(Particle_t const& p)
    {
        auto& part = Super::emplace_back(p);
        cellMap_.add(particles_, particles_.size() - 1);
        return part;
    }

    template<typename... Args>
    auto& emplace_back(Args const&... args)
    {
        auto& part = Super::emplace_back(args...);
        cellMap_.add(particles_, particles_.size() - 1);
        return part;
    }
    template<typename... Args>
    auto& emplace_back(Args&&... args)
    {
        auto& part = Super::emplace_back(args...);
        cellMap_.add(particles_, particles_.size() - 1);
        return part;
    }

    void push_back(Particle_t const& p)
    {
        Super::push_back(p);
        cellMap_.add(particles_, particles_.size() - 1);
    }

    void push_back(Particle_t&& p)
    {
        Super::push_back(std::forward<Particle_t>(p));
        cellMap_.add(particles_, particles_.size() - 1);
    }


    void map_particles() const { cellMap_.add(particles_); }
    void empty_map() { cellMap_.empty(); }

    void map_particles(std::size_t const first)
    {
        cellMap_.add(particles_, first, particles_.size());
    }

    void remap()
    {
        empty_map();
        map_particles();
    };

    // appended to (or resized) behind the map's back, e.g. by a tile set: mapped again
    template<auto type>
    void on_appended()
    {
        remap();
    }

    template<typename... Args>
    auto nbr_particles_in(Args&&... args) const
    {
        return cellMap_.size(args...);
    }

    void export_particles(box_t const& box, auto& dest) const
    {
        DAMN_LOG_SCOPE(3, "Particles::export_particles");
        cellMap_.export_to(box, *this, dest);
    }

    template<typename Dest, typename Fn>
    void export_particles(box_t const& box, Dest& dest, Fn&& fn) const
    {
        DAMN_LOG_SCOPE(3, "Particles::export_particles (Fn)");
        cellMap_.export_to(box, *this, dest, std::forward<Fn>(fn));
    }

    template<typename Fn>
    void export_particles(box_t const& box, std::vector<Particle_t>& dest, Fn&& fn) const
    {
        DAMN_LOG_SCOPE(3, "Particles::export_particles (box, vector, Fn)");
        cellMap_.export_to(box, *this, dest, std::forward<Fn>(fn));
    }

    template<typename Predicate>
    void export_particles(This& dest, Predicate&& pred) const
    {
        DAMN_LOG_SCOPE(3, "Particles::export_particles (Fn,vector)");
        cellMap_.export_if(*this, dest, std::forward<Predicate>(pred));
    }


    template<typename Cell>
    void change_icell(Cell const& newCell, std::size_t particleIndex)
    {
        auto oldCell                      = particles_[particleIndex].iCell();
        particles_[particleIndex].iCell() = newCell;
        auto const box_is_valid           = box_.size() > 1;
        if (box_is_valid)
            cellMap_.update(particles_, particleIndex, oldCell);
    }


    template<typename IndexRange, typename Predicate>
    auto partition(IndexRange&& range, Predicate&& pred)
    {
        return cellMap_.partition(range, std::forward<Predicate>(pred));
    }

    template<typename CellIndex>
    void print(CellIndex const& cell) const
    {
        cellMap_.print(cell);
    }


    void sortMapping() const { cellMap_.sort(); }

    MKN_KUL_FN_SIG_RET bool is_consistent() const
    {
        if (particles_.size() != cellMap_.size())
            return false;

        for (std::size_t pidx = 0; pidx < particles_.size(); ++pidx)
            if (!cellMap_(particles_[pidx].iCell()).is_indexed(pidx))
                return false;
        return true;
    }



    void check() const
    {
        if (particles_.size() != cellMap_.size())
        {
            DAMN_LOG_LINE_STR(particles_.size());
            DAMN_LOG_LINE_STR(cellMap_.size());
        }

        mkn::kul::abort_if(particles_.size() != cellMap_.size());
        mkn::kul::abort_if(!is_consistent());

        // throw std::runtime_error("particle array not mapped, map.size() != array.size()");
    }


    // template<template<typename, std::size_t> typename Arr>
    // MKN_KUL_FN_SIG_RET auto& map(Arr<std::uint32_t, dimension> const& arr)
    // {
    //     return cellMap_(arr);
    // }

    // template<template<typename, std::size_t> typename Arr>
    // MKN_KUL_FN_SIG_RET auto& map(Arr<std::uint32_t, dimension> const& arr) const
    // {
    //     return cellMap_(arr);
    // }

    // AMR INDEXES!
    MKN_KUL_FN_SIG_RET auto& map(auto const& arr) { return cellMap_(arr); }
    MKN_KUL_FN_SIG_RET auto& map(auto const& arr) const { return cellMap_(arr); }

    using Super::swap;
    // the CellMap follows the particles
    void swap(std::size_t const& a, std::size_t const& b)
    {
        if (a == b)
            return;
        cellMap_(particles_[a].iCell()).updateIndex(a, b);
        cellMap_(particles_[b].iCell()).updateIndex(b, a);
        Super::swap(a, b);
    }

    auto& box() const { return box_; }
};

} // namespace plamn::core

#endif /* PLAMN_CORE_DATA_PARTICLES_MUTATORS_MAPPED_HPP */
