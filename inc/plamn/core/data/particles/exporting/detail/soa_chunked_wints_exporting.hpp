#ifndef PLAMN_CORE_DATA_PARTICLES_EXPORTING_DETAIL_SOA_CHUNKED_WINTS_EXPORTING
#define PLAMN_CORE_DATA_PARTICLES_EXPORTING_DETAIL_SOA_CHUNKED_WINTS_EXPORTING

// SoAChunkedWinTS: its tiles SoAChunked arrays, each one exported as SoAChunked's (whole chunks
//  dropped, on any allocator); moved particles collected over the tiles, appended to the
//  destination at once (into the tiles owning their cells, or one array's chunks): on the host,
//  CPU only

#include "plamn/core/data/particles/exporting/detail/soa_exporting.hpp" // IWYU pragma: keep (Tile_t)
#include "plamn/core/data/particles/mutators/chunked/on_device.hpp"
#include "plamn/core/data/particles/particles_def.hpp"

#include "damn/core/geometry/point.hpp"
#include "damn/core/memory/allocators.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace damn::core
{
template<typename Type, std::size_t dim>
struct Box;
} // namespace damn::core

namespace plamn::core
{
template<auto layout_mde, auto alloc_mde>
struct ParticlesExporter;

template<auto alloc_mde>
struct ParticlesExporter<LayoutMode::SoAChunkedWinTS, alloc_mde>
{
    auto constexpr static layout_mode = LayoutMode::SoAChunkedWinTS;
    auto constexpr static alloc_mode  = alloc_mde;
    using Tile_t                      = ParticlesExporter<LayoutMode::SoAChunked, alloc_mde>;

    template<typename Src, typename Box_t>
    void delete_particles_in(Src& src, Box_t const& box)
    {
        for (auto& tile : src())
            Tile_t{}.delete_particles_in(tile(), box);
        src.on_appended();
    }
    template<typename Src, typename Box_t>
    void delete_particles_not_in(Src& src, Box_t const& box)
    {
        for (auto& tile : src())
            Tile_t{}.delete_particles_not_in(tile(), box);
        src.on_appended();
    }

    template<typename Dst, typename Src, std::size_t dim>
        requires(alloc_mde == damn::AllocatorMode::CPU)
    void move_in_domain(Dst& dst, Src& src, damn::core::Box<int, dim> const& domain_box)
    {
        move_(dst, src, [&](auto const& cell) { return isIn(point_(cell), domain_box); });
    }
    template<typename Dst, typename Src, std::size_t dim>
        requires(alloc_mde == damn::AllocatorMode::CPU)
    void move_in_ghost_layer(Dst& dst, Src& src, damn::core::Box<int, dim> const& domain_box,
                             damn::core::Box<int, dim> const& ghost_box)
    {
        move_(dst, src, [&](auto const& cell) {
            return isIn(point_(cell), ghost_box) and !isIn(point_(cell), domain_box);
        });
    }
    template<typename Dst, typename Src, std::size_t dim, typename Boxes>
        requires(alloc_mde == damn::AllocatorMode::CPU)
    void move_in_ghost_layer(Dst& dst, Src& src, damn::core::Box<int, dim> const& domain_box,
                             Boxes const& ghost_boxes)
    {
        for (auto const& gb : ghost_boxes)
            move_in_ghost_layer(dst, src, domain_box, gb);
    }

private:
    // the chunks of take(cell): their particles collected, the chunks dropped, appended to dst
    template<typename Dst, typename Src>
    static void move_(Dst& dst, Src& src, auto const& take)
    {
        using Particle_t = Src::Particle_t;
        static thread_local std::vector<Particle_t> moved; // the thread's: patches at once
        moved.clear();
        for (auto& tile : src())
        {
            auto& ps = tile();
            ps.for_each_cell([&](auto const& cell, std::size_t const b, std::size_t const size) {
                if (take(cell))
                    for (std::size_t i = b; i < b + size; ++i)
                        moved.push_back(ps.copy(i, cell));
            });
            chunked::drop_chunks(ps, take);
        }
        src.on_appended();
        dst.append_all(moved);
    }

    template<std::size_t dim>
    static auto point_(std::array<int, dim> const& cell)
    {
        return damn::core::Point<int, dim>{cell};
    }
};

} // namespace plamn::core

#endif /* PLAMN_CORE_DATA_PARTICLES_EXPORTING_DETAIL_SOA_CHUNKED_WINTS_EXPORTING */
