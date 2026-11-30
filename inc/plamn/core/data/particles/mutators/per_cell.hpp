#ifndef PLAMN_CORE_DATA_PARTICLES_MUTATORS_PER_CELL_HPP
#define PLAMN_CORE_DATA_PARTICLES_MUTATORS_PER_CELL_HPP

#include "damn/core/data/ndarray/ndarray_view.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/logger.hpp"
#include "mkn/kul/std/array.hpp"
#include "mkn/kul/math.hpp"
#include "mkn/kul/for.hpp"
#include "damn/core/operators.hpp"
#include "damn/core/math/sort.hpp"
#include "damn/core/memory/span.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/sys/monitoring.hpp"
#include "damn/core/data/ndarray/ndarray_vector.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/data/particles/particle_translation_tracking.hpp"
#include "phlop/timing/scope.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/def.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#if DAMN_HAVE_THRUST
#include "plamn/core/data/particles/storage/soa.hpp"
#endif

namespace plamn::core
{

template<typename Particles>
class PerCellSpan : public ParticleTranslationTrackerSpan<Particles::dimension>
{
    using Base = ParticleTranslationTrackerSpan<Particles::dimension>;

protected:
    using Base::add_into_;
    using Base::box_;
    using Base::cap_;
    using Base::gap_idx_;
    using Base::gaps_;
    using Base::ghost_box_;
    using Base::left_;
    using Base::size_;

public:
    using SIZE_T                     = typename Base::SIZE_T;
    auto static constexpr alloc_mode = Particles::alloc_mode;
    auto static constexpr dim        = Particles::dimension;
    using This                       = PerCellSpan<Particles>;
    using lobox_t                    = damn::core::Box<std::uint32_t, dim>;
    using per_cell_particles         = Particles;
    using locell_t                   = std::array<std::uint32_t, dim>;
    using Base::box;
    using Base::ghost_box;
    using Base::local_box;
    using Base::local_cell;
    using Base::size;

public:
    auto static constexpr dimension    = dim;
    auto static constexpr storage_mode = StorageMode::SPAN;
    using Particle_t                   = typename ParticleDefaults<dim>::Particle_t;
    using view_t                       = PerCellSpan<Particles>;

    PerCellSpan() = default; // a tile's span before it is pointed at its storage

    template<typename PerCellArray>
    PerCellSpan(PerCellArray& arr);

    // a tile's span re-pointed at its storage (mutators/tiled.hpp)
    template<typename PerCellArray>
    void reset(PerCellArray& arr)
    {
        *this = PerCellSpan{arr};
    }

    auto size(std::size_t const& idx) const DAMN_ALL { return particles_.data()[idx].size(); }

    // the tiled container's hooks (doc/core/data/particles/mutators/tiled.md), atomic: a leaver at
    // its
    //  old cell, an arrival expected at its new one
    void register_leaver(std::array<int, dim> const& old_cell, std::size_t const idx) DAMN_ALL;
    void expect_arrival(std::array<int, dim> const& new_cell) DAMN_ALL;

    // every registered leaver into dst_of(its new cell), a span of the same type (nullptr: none,
    //  only removed), capacity reserved from the arrivals
    void copy_out(auto const& dst_of) DAMN_ALL;

    // every cell's registered leavers swap-popped, its counters zeroed
    void remove_registered() DAMN_ALL;

    auto& operator()() const { return particles_; }
    auto& operator()(locell_t const& cell) DAMN_ALL { return particles_(cell); }
    auto& operator()(locell_t const& cell) const DAMN_ALL { return particles_(cell); }

    // CPU: every cell on the host; GPU_UNIFIED: a kernel thread per cell, on args' stream
    template<std::uint8_t PHASE = 0, auto type = ParticleType::Domain, typename... Args>
    void sync(Args&&... args);

    // sync()'s kernels, the cell from damn::kernel::idx()
    template<std::uint8_t PHASE = 0, auto type = ParticleType::Domain>
    void sync_add_new() DAMN_ALL;

    template<std::uint8_t PHASE = 0, auto type = ParticleType::Domain>
    void sync_rm_left() DAMN_ALL;

    template<std::uint8_t PHASE = 0, auto type = ParticleType::Domain>
    void sync_add_new(locell_t const& bix) DAMN_ALL;

    template<std::uint8_t PHASE = 0, auto type = ParticleType::Domain>
    void sync_rm_left(locell_t const& bix) DAMN_ALL;

    // false: the cell is full
    bool append_from(locell_t const& bix, auto const& src, std::size_t const idx) DAMN_ALL;

    void static sort(auto from, auto to) DAMN_ALL { damn::core::seq_sort(from, to); }

    void clear()
    {
        damn::core::for_each_point(local_box(), [&](auto const& bix) { particles_(bix).clear(); });
        size_ = 0;
    }

protected:
    template<typename PerCellArray>
    auto resolve(PerCellArray& arr)
    {
        if constexpr (PerCellArray::storage_mode == StorageMode::SPAN)
            return arr.particles_;
        else
        {
            arr.check();
            return *arr.particles_views_;
        }
    }

    template<typename PerCellArray>
    auto resolve_gaps(PerCellArray& arr)
    {
        if constexpr (PerCellArray::storage_mode == StorageMode::SPAN)
            return arr.gaps_;
        else
        {
            arr.check();
            return *arr.gap_views_;
        }
    }

    damn::core::NdArrayView<dim, Particles> particles_;
    damn::core::NdArrayView<dim, SIZE_T> off_sets_;

}; // PerCellSpan


template<typename Particles>
class PerCellVector : public ParticleTranslationTracker<Particles::dimension, Particles::alloc_mode>
{
    template<typename>
    friend class PerCellSpan;

    bool static constexpr c_order = true;
    using This                    = PerCellVector<Particles>;
    using Base = ParticleTranslationTracker<Particles::dimension, Particles::alloc_mode>;

protected:
    using Base::add_into_;
    using Base::box_;
    using Base::cap_;
    using Base::cell_size_;
    using Base::gap_idx_;
    using Base::gap_views_;
    using Base::gaps_;
    using Base::ghost_box_;
    using Base::ghost_cells_;
    using Base::left_;

public:
    using SIZE_T                       = typename Base::SIZE_T;
    auto static constexpr dim          = Particles::dimension;
    auto static constexpr alloc_mode   = Particles::alloc_mode;
    auto static constexpr layout_mode  = Particles::layout_mode;
    auto static constexpr storage_mode = StorageMode::VECTOR;
    auto static constexpr dimension    = dim;
    using box_t                        = damn::core::Box<int, dim>;
    using lobox_t                      = damn::core::Box<std::uint32_t, dim>;
    using locell_t                     = std::array<std::uint32_t, dim>;
    using Particle_t                   = typename ParticleDefaults<dim>::Particle_t;
    using value_type                   = Particle_t;
    using PSpan_t                      = typename Particles::view_t;
    using view_t                       = PerCellSpan<PSpan_t>;
    using per_cell_particles           = Particles;
    using per_tile_particles           = Particles; // MultiBoris compatibility

    using size_t_vector   = Base::size_t_vector;
    using particle_vector = Base::template vector_t<Particle_t>;

    using Base::box;
    using Base::ghost_box;
    using Base::local_box;
    using Base::local_cell;
    using Base::total_size;
    using Base::zero_bookkeeping;

    PerCellVector(box_t const& box = {}, std::size_t ghost_cells = 0)
        : Base{box, ghost_cells}
    {
        reset_views();
    }

    PerCellVector(PerCellVector const& from)            = default;
    PerCellVector(PerCellVector&& from)                 = default;
    PerCellVector& operator=(PerCellVector&& from)      = default;
    PerCellVector& operator=(PerCellVector const& from) = default;

    auto size() const { return total_size; }
    auto size(std::array<std::uint32_t, dim> const& icell) const { return cell_size_(icell); }
    auto size(std::size_t const& idx) const { return cell_size_.data()[idx]; }

    void _inc(locell_t const& locell)
    {
        ++total_size;
        ++cell_size_(locell);
    }

    template<bool inc_ = true>
    void emplace_back(Particle_t const& p)
    {
        auto const locell = local_cell(p.iCell());
        particles_(locell).emplace_back(p);
        if constexpr (inc_)
            _inc(locell);
    }

    template<bool inc_ = true>
    void emplace_back(Particles& dst, Particles const& src, std::size_t const& idx)
    {
        dst.emplace_back(src, idx);
    }


    template<typename... Args>
    void emplace_back(double const weight, Args&&... args)
    {
        this->emplace_back(Particle_t{weight, args...});
    }


    void push_back(Particle_t&& p) { emplace_back(p); }
    void push_back(Particle_t const& p) { emplace_back(p); }

    void reset_views()
    {
        particles_views_ = damn::core::generate_from<alloc_mode>(
            [&](auto const i) {
                return PSpan_t{*(particles_.data() + i), *(cell_size_.data() + i)};
            },
            particles_);
        gap_views_ = damn::core::generate_from<alloc_mode>(
            [&](auto const i) { return damn::core::make_span(*(gaps_.data() + i)); }, gaps_);
    }


    auto& operator()() const { return particles_; }
    auto& operator()(locell_t const& cell) { return particles_(cell); }
    auto& operator()(std::uint32_t const& cell) { return particles_.data() + cell; }
    auto& operator()(locell_t const& cell) const { return particles_(cell); }
    auto& operator()(std::uint32_t const& cell) const { return particles_.data() + cell; }

    // recount, gap sizing, views: after a raw append, or the end of on_moved()
    template<auto type = ParticleType::Domain>
    void on_appended();

    // applies move_check's registered moves: doc/core/data/particles/mutators/per_cell.md
    template<auto type>
    void on_moved();

    // every cell grown by its expected arrivals, its view at the pre-move size: the tiled
    //  container's copies append there
    void reserve_arrivals();

    // every cell's gaps grown to its size: registrations have room, whatever appended
    void grow_gaps();

    template<auto type>
    void sync_moved();


    template<auto type>
    void sync_add_new();

    template<auto type>
    void sync_rm_left();

    void clear();

    auto& insert(PerCellVector const& src);

    void static resize(Particles& ps, std::size_t const& s, bool const& copy = true)
    {
        resize(ps.particles_, s, copy);
    }

    template<typename V>
    void static resize(V& v, std::size_t const& s, bool const& copy = true)
    {
        v.resize(s, copy);
    }

    void static reserve(Particles& ps, std::size_t const& s, bool const& copy = true)
    {
        reserve(ps.particles_, s, copy);
    }

    template<typename V>
    void static reserve(V& v, std::size_t const& s, bool const& copy = true)
    {
        if (s > v.capacity())
            damn::core::MemoryMonitoring::LOG(__PRETTY_FUNCTION__);

        v.reserve(s, copy);
    }

protected:
    static void on_box(auto&& box, auto&& fn) { damn::core::for_each_point(box, fn); };

    static void on_box_list(auto&& boxlist, auto&& fn)
    {
        for (auto const& box : boxlist)
            on_box(box, fn);
    };

    void on_domain(auto&& fn) const { on_box(local_box(box()), fn); };
    void on_ghost_box(auto&& fn) { on_box(local_box(), fn); };
    void on_ghost_layer(auto&& fn) const { on_box_list(local_box().remove(local_box(box())), fn); };
    void on_ghost_layer_plus_2_domain(auto&& fn) const
    {
        on_box_list(local_box().remove(damn::core::shrink(local_box(box()), 2)), fn);
    };


    damn::core::NdArrayVector<dim, Particles, c_order, alloc_mode> particles_{local_box().shape()};
    damn::core::NdArrayVector<dim, PSpan_t, c_order, alloc_mode> particles_views_{
        local_box().shape()};
    damn::core::NdArrayVector<dim, SIZE_T, c_order, alloc_mode> off_sets_{local_box().shape()};

}; // PerCellVector<Particles>


template<typename Particles>
auto& PerCellVector<Particles>::insert(PerCellVector const& src)
{
    std::size_t added = 0;
    damn::core::for_each_point(local_box(box()), [&](auto const& bix) {
        auto& from = src(bix);
        auto& to   = (*this)(bix);
        added += from.size();
        to.reserve(to.size() + from.size());
        std::copy(from.begin(), from.end(), std::back_inserter(to));
    });
    if (added)
        on_appended();

    return *this;
}


template<typename Particles>
template<auto type>
void PerCellVector<Particles>::sync_moved()
{
    static_assert(std::is_same_v<decltype(type), ParticleType>);

    damn::core::for_each_point(local_box(), [&](auto const& bix) {
        auto& real      = particles_(bix);
        cell_size_(bix) = real.size();
        resize(real, real.size() + add_into_(bix)); // arrivals assigned in sync_add_new
    });
}



// a registered departure's own iCell() is already its new cell
template<typename Particles>
template<auto type>
void PerCellVector<Particles>::sync_add_new()
{
    // assigned into the slots sync_moved's resize opened, never emplaced: per cell sizes stay
    //  stable for the rm pass
    damn::core::for_each_point(local_box(), [&](auto const& bix) {
        auto& real            = particles_(bix);
        auto const& gaps      = gaps_(bix);
        auto const& gaps_size = gap_idx_(bix);
        for (std::size_t gidx = 0; gidx < gaps_size; ++gidx)
        {
            auto const& idx   = gaps[gidx];
            auto const& icell = real[idx].iCell();
            if (not isIn(icell, ghost_box()))
                continue; // left the ghost box (level ghost): the rm pass deletes it
            auto const newcell = local_cell(icell);
            particles_(newcell).assign(real, idx, cell_size_(newcell) + left_(newcell)++);
        }
    });
}

// descending order keeps the indexes still to remove valid
template<typename Particles>
template<auto type>
void PerCellVector<Particles>::sync_rm_left()
{
    damn::core::for_each_point(local_box(), [&](auto const& bix) {
        auto const& gaps_size = gap_idx_(bix);
        {
            auto& gaps = gaps_(bix);
            std::sort(gaps.begin(), gaps.begin() + gaps_size, std::greater<>());
        }
        auto& real       = particles_(bix);
        auto const& gaps = gaps_(bix);
        for (std::size_t gidx = 0; gidx < gaps_size; ++gidx)
        {
            auto const& idx = gaps[gidx];
            real.assign(real.size() - 1, idx);
            real.pop_back();
        }
        gap_idx_(bix)  = 0;
        add_into_(bix) = 0;
        left_(bix)     = 0;
    });
}

template<typename Particles>
template<auto type>
void PerCellVector<Particles>::on_appended()
{
    static_assert(std::is_same_v<decltype(type), ParticleType>);
    static_assert(type != ParticleType::All);

    DAMN_LOG_SCOPE(3, "PerCellVector::on_appended");
    damn::core::MemoryMonitoring::LOG(__PRETTY_FUNCTION__);

    total_size = 0;
    damn::core::for_each_point(local_box(), [&](auto const& bix) {
        total_size += (cell_size_(bix) = particles_(bix).size());
    });

    auto const per_cell = [&](auto& bix) {
        auto const& cs  = cell_size_(bix);
        auto const& cap = particles_(bix).capacity();
        auto& gaps      = gaps_(bix);
        if (gaps.size() < cs)
        {
            reserve(gaps, cap, false);
            resize(gaps, cs, false);
        }
        cap_(bix) = cap;
    };

    if constexpr (type == ParticleType::Domain)
        on_ghost_box(per_cell);
    else
        on_ghost_layer_plus_2_domain(per_cell);

    reset_views();
}

template<typename Particles>
void PerCellVector<Particles>::clear()
{
    damn::core::for_each_point(local_box(), [&](auto const& bix) { particles_(bix).clear(); });
    total_size = 0;

    // iteration / size() go through cell_size_, not the cells' own size(): stale, clear()
    //  would be a no-op
    zero_bookkeeping();
    reset_views();
}


template<typename Super_>
struct PerCellParticles : public Super_
{
    using Super              = Super_;
    using This               = PerCellParticles<Super>;
    using Particle_t         = typename Super::Particle_t;
    using per_cell_particles = typename Super::per_cell_particles;
    using view_t             = PerCellParticles<typename Super::view_t>;

    auto static constexpr alloc_mode   = Super::alloc_mode;
    auto static constexpr dimension    = Super::dimension;
    auto static constexpr storage_mode = Super::storage_mode;
    auto static constexpr size_of_particle() { return sizeof(Particle_t); }

    using Super::local_box;
    using Super::particles_;
    using Super::size;

    template<typename... Args>
    PerCellParticles(Args&&... args)
        : Super{std::forward<Args>(args)...}
    {
    }

    PerCellParticles(PerCellParticles const& from)            = default;
    PerCellParticles(PerCellParticles&& from)                 = default;
    PerCellParticles& operator=(PerCellParticles&& from)      = default;
    PerCellParticles& operator=(PerCellParticles const& from) = default;

    auto data() const DAMN_ALL { return particles_.data(); }
    auto data() DAMN_ALL { return particles_.data(); }

    template<auto S = storage_mode, typename = std::enable_if_t<S == StorageMode::VECTOR>>
    auto operator[](damn::core::Box<std::uint32_t, dimension> const& local) const
    {
        std::vector<Particle_t> out;
        std::size_t n = 0;
        damn::core::for_each_point(local,
                                   [&](auto const& b) { n += particles_(b.toArray()).size(); });
        out.reserve(n);
        damn::core::for_each_point(local, [&](auto const& b) {
            std::copy(particles_(b).begin(), particles_(b).end(), std::back_inserter(out));
        });
        return out;
    }
    template<auto S = storage_mode, typename = std::enable_if_t<S == StorageMode::VECTOR>>
    auto operator[](damn::core::Box<int, dimension> const& amr) const
    {
        return (*this)[Super::local_box(amr)];
    }

    Super& operator*() { return *this; }
    Super const& operator*() const { return *this; }

    // particle already in its new cell, pt the old: registers only, on_moved() applies
    template<auto particle_type>
    auto& move_check(auto const& pt, std::size_t const& idx, auto& particle) DAMN_ALL;

    void print() const {}
    void check() const {}

    auto max_size() const
    {
        return mkn::kul::math::max_from(
            this->particles_, [](auto const& v, auto const& i) { return v.data()[i].size(); });
    }
}; // PerCellParticles<Super>


template<typename Super_>
template<auto particle_type>
auto& PerCellParticles<Super_>::move_check(auto const& pt, std::size_t const& idx,
                                           auto& particle) DAMN_ALL
{
    static_assert(mkn::kul::any_in(particle_type, ParticleType::Domain, ParticleType::LevelGhost));
    bool constexpr static ATOMIC = true;
    bool constexpr static GPU    = alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
    using Op                     = damn::core::Operators<typename Super::SIZE_T, ATOMIC, GPU>;

    auto const& newcell = particle.iCell();
    if (mkn::kul::array_equals(newcell, pt.icell))
        return *this;

    auto const old_lcl_cell = Super::local_cell(pt.icell);
    Super::gaps_(old_lcl_cell)[Op{Super::gap_idx_(old_lcl_cell)}.increment_return_old()] = idx;
    if (isIn(newcell, Super::ghost_box()))
        Op{Super::add_into_(Super::local_cell(newcell))}.increment_return_old();

    return *this;
}


template<typename Particles>
template<typename PerCellArray>
PerCellSpan<Particles>::PerCellSpan(PerCellArray& arr)
    : Base{{.gaps            = resolve_gaps(arr),
            .gap_idx         = arr.gap_idx_,
            .add_into        = arr.add_into_,
            .cap             = arr.cap_,
            .left            = arr.left_,
            .size            = arr.size(),
            .box             = arr.box_,
            .ghost_box       = arr.ghost_box(),
            .local_ghost_box = arr.local_box()}}
    , particles_{resolve(arr)}
    , off_sets_{arr.off_sets_}
{
}

template<typename Particles>
bool PerCellSpan<Particles>::append_from(locell_t const& bix, auto const& src,
                                         std::size_t const idx) DAMN_ALL
{
    bool constexpr static atomic = true;
    bool constexpr static GPU    = alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
    auto const& cap              = cap_(bix);
    auto& nparts                 = particles_(bix);
    using Op   = damn::core::Operators<std::decay_t<decltype(*nparts.size_address())>, atomic, GPU>;
    auto npidx = nparts.size();
    while (true)
    {
        if (npidx >= cap)
            return false;
        auto const old = Op::compare_and_swap(nparts.size_address(), npidx, npidx + 1);
        if (npidx != old)
        {
            ++npidx;
            continue;
        }
        break;
    }
    nparts.assign(src, idx, npidx);
    return true;
}

template<typename Particles>
template<std::uint8_t PHASE, auto type, typename... Args>
void PerCellSpan<Particles>::sync(Args&&... args)
{
    DAMN_LOG_SCOPE(1, "PerCellSpan::sync");

    if constexpr (alloc_mode == damn::AllocatorMode::CPU)
    {
        damn::core::for_each_point(
            local_box(), [&](auto const& bix) { sync_add_new<PHASE, type>(bix.toArray()); });

        damn::core::for_each_point(
            local_box(), [&](auto const& bix) { sync_rm_left<PHASE, type>(bix.toArray()); });
    }
    else if constexpr (alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
    {
        DAMN_WITH_MKN_GPU({
            auto view         = *this;
            auto const& gabox = local_box();
            if constexpr (sizeof...(Args) == 0)
            {
                damn::kernel::launch(gabox.size(), [=] DAMN_ALL() mutable {
                    view.template sync_add_new<PHASE, type>();
                });
                damn::kernel::launch(gabox.size(), [=] DAMN_ALL() mutable {
                    view.template sync_rm_left<PHASE, type>();
                });
            }
            else
            {
                auto const& [stream] = std::forward_as_tuple(args...);
                damn::kernel::launch(stream, gabox.size(), [=] DAMN_ALL() mutable {
                    view.template sync_add_new<PHASE, type>();
                });
                damn::kernel::launch(stream, gabox.size(), [=] DAMN_ALL() mutable {
                    view.template sync_rm_left<PHASE, type>();
                });
            }
        })
    }
}


template<typename Particles>
template<std::uint8_t PHASE, auto type>
void PerCellSpan<Particles>::sync_add_new() DAMN_ALL
{
#if DAMN_HAVE_MKN_GPU
    sync_add_new<PHASE, type>(damn::core::point_at(local_box(), damn::kernel::idx()).toArray());
#endif // DAMN_HAVE_MKN_GPU
}

template<typename Particles>
template<std::uint8_t PHASE, auto type>
void PerCellSpan<Particles>::sync_add_new(locell_t const& bix) DAMN_ALL
{
    auto const& n_gaps = gap_idx_(bix);
    auto& gaps         = gaps_(bix);
    sort(gaps.data(), gaps.data() + n_gaps /*, std::greater<>()*/);
    auto& real = particles_(bix);
    auto& left = left_(bix);
    for (std::size_t i = 0; i < n_gaps; ++i)
    {
        auto const& gidx    = gaps[n_gaps - (1 + i)];
        auto const& newcell = real[gidx].iCell();
        if (not isIn(newcell, ghost_box()))
        { // outside this tile's storage: nowhere to append, still removed (left counts them)
            ++left;
            continue;
        }
        if (!append_from(local_cell(newcell), real, gidx))
            return;
        ++left;
    }
}


template<typename Particles>
template<std::uint8_t PHASE, auto type>
void PerCellSpan<Particles>::sync_rm_left() DAMN_ALL
{
#if DAMN_HAVE_MKN_GPU
    sync_rm_left<PHASE, type>(damn::core::point_at(local_box(), damn::kernel::idx()).toArray());
#endif // DAMN_HAVE_MKN_GPU
}

template<typename Particles>
template<std::uint8_t PHASE, auto type>
void PerCellSpan<Particles>::sync_rm_left(locell_t const& bix) DAMN_ALL
{
    // descending (gaps sorted ascending by sync_add_new / copy_out): the indexes still to remove
    //  stay valid
    auto const& gaps = gaps_(bix);
    auto& real       = particles_(bix);
    auto& left       = left_(bix);
    auto& gaps_size  = gap_idx_(bix);
    while (left)
    {
        real.assign(real.size() - 1, gaps[gaps_size - 1]);
        real.pop_back();
        --gaps_size;
        --left;
    }
    add_into_(bix) = 0;
}

template<typename Particles>
void PerCellVector<Particles>::reserve_arrivals()
{
    damn::core::for_each_point(local_box(), [&](auto const& bix) {
        auto& real          = particles_(bix);
        auto const old_size = real.size();
        cell_size_(bix)     = old_size;           // the views' size: the copies append from there
        reserve(real, old_size + add_into_(bix)); // the copies land before the leavers go
        resize(real, old_size + add_into_(bix) - gap_idx_(bix));
        cap_(bix) = real.capacity();
    });
    reset_views();
}

template<typename Particles>
void PerCellVector<Particles>::grow_gaps()
{
    damn::core::for_each_point(local_box(), [&](auto const& bix) {
        auto const& real = particles_(bix);
        if (auto& gaps = gaps_(bix); gaps.size() < real.size())
        {
            reserve(gaps, real.capacity(), false);
            resize(gaps, real.size(), false);
        }
    });
}

template<typename Particles>
void PerCellSpan<Particles>::register_leaver(std::array<int, dim> const& old_cell,
                                             std::size_t const idx) DAMN_ALL
{
    using Op = damn::core::Operators<SIZE_T, true, alloc_mode == damn::AllocatorMode::GPU_UNIFIED>;
    auto const c = local_cell(old_cell);
    auto const k = Op{gap_idx_(c)}.increment_return_old();
    DAMN_ASSERT(k < gaps_(c).size());
    gaps_(c)[k] = idx;
}

template<typename Particles>
void PerCellSpan<Particles>::expect_arrival(std::array<int, dim> const& new_cell) DAMN_ALL
{
    using Op = damn::core::Operators<SIZE_T, true, alloc_mode == damn::AllocatorMode::GPU_UNIFIED>;
    Op{add_into_(local_cell(new_cell))}.increment_return_old();
}

template<typename Particles>
void PerCellSpan<Particles>::copy_out(auto const& dst_of) DAMN_ALL
{
    auto const& lbox = local_box();
    for (std::size_t ci = 0; ci < lbox.size(); ++ci)
    {
        auto const bix     = damn::core::point_at(lbox, ci).toArray();
        auto const& n_gaps = gap_idx_(bix);
        if (!n_gaps)
            continue;
        auto& gaps = gaps_(bix);
        sort(gaps.data(), gaps.data() + n_gaps);
        auto& real = particles_(bix);
        auto& left = left_(bix);
        for (std::size_t i = 0; i < n_gaps; ++i)
        {
            auto const gidx  = gaps[n_gaps - (1 + i)];
            auto const& cell = real[gidx].iCell();
            if (auto* const dst = dst_of(cell))
            {
                [[maybe_unused]] bool const ok
                    = dst->append_from(dst->local_cell(cell), real, gidx);
                DAMN_ASSERT(ok);
            }
            ++left;
        }
    }
}

template<typename Particles>
void PerCellSpan<Particles>::remove_registered() DAMN_ALL
{
    auto const& lbox = local_box();
    for (std::size_t ci = 0; ci < lbox.size(); ++ci)
        sync_rm_left<0, ParticleType::Domain>(damn::core::point_at(lbox, ci).toArray());
}

template<typename Particles>
template<auto type>
void PerCellVector<Particles>::on_moved()
{
    sync_moved<type>();
    sync_add_new<type>();
    sync_rm_left<type>();
    on_appended<type>();
}

} // namespace plamn::core

#endif /* PLAMN_CORE_DATA_PARTICLES_MUTATORS_PER_CELL_HPP */
