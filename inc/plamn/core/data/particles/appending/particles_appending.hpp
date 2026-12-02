#ifndef PLAMN_CORE_DATA_PARTICLES_APPENDING_PARTICLES_APPENDING
#define PLAMN_CORE_DATA_PARTICLES_APPENDING_PARTICLES_APPENDING

#include "plamn/core/data/particles/appending/detail/aos_appending.hpp"
#include "plamn/core/data/particles/appending/detail/def_appending.hpp"
#include "plamn/core/data/particles/appending/detail/soa_appending.hpp"
#include "plamn/core/data/particles/appending/detail/soa_chunked_appending.hpp" // IWYU pragma: keep
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/def.hpp"

#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/logger.hpp"

#include "mkn/kul/string.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <string_view>

namespace plamn::core
{
template<auto src_layout_mde, auto src_alloc_mde, auto dst_layout_mde, auto dst_alloc_mde>
struct ParticlesAppender;


// arrival room: particles_def.hpp's default_over_alloc

// the cells on the outer layer of box: a box 2 cells or less wide in some direction has no
//  interior, all its cells count
MKN_KUL_FN_SIG_RET std::size_t border_cells(auto const& box)
{
    std::size_t all = 1, interior = 1;
    for (auto const n : box.shape())
    {
        all *= static_cast<std::size_t>(n);
        interior *= n > 2 ? static_cast<std::size_t>(n - 2) : 0;
    }
    return all - interior;
}

MKN_KUL_FN_SIG_RET std::size_t arrival_room(auto const& box, std::size_t const ppc,
                                            double const over_alloc)
{
    assert(over_alloc >= 0);
    return static_cast<std::size_t>(
        std::ceil(static_cast<double>(border_cells(box) * ppc) * over_alloc));
}

// one box at a time, no domain / ghost distinction: overlapping boxes over several calls
//  over-reserve the overlap; with each region's arrival room
template<typename Dst, typename Box_t>
void reserve(Dst& dst, Box_t const& box, std::size_t const& ppc,
             double const over_alloc = over_alloc_fraction<Dst::layout_mode>())
{
    using enum LayoutMode;
    // a cell's storage: the cell its own border
    auto const per_cell = ppc + arrival_room(Box_t{box.lower, box.lower}, ppc, over_alloc);

    if constexpr (Dst::layout_mode == AoSPC)
    {
        // its cells span the whole ghost box
        for_each_point(box, [&](auto const& bix) { dst(dst.local_cell(*bix)).reserve(per_cell); });
    }
    else if constexpr (Dst::layout_mode == AoSPCTS)
    {
        // per cell tiles, no tile reserve. box * tile misses the clamp-owned ghost cells
        //  outside a tile's box: reserve is a hint
        for (auto& tile : dst())
            if (auto const overlap = box * tile)
                damn::core::for_each_point(tile().local_box(*overlap),
                                           [&](auto const& bix) { tile()(bix).reserve(per_cell); });
    }
    else if constexpr (is_tiled(Dst::layout_mode))
    {
        // box * tile misses the clamp-owned ghost cells outside a tile's box: reserve is a hint
        for (auto& tile : dst())
            if (auto const overlap = box * tile)
                tile().reserve(tile().size() + ppc * overlap->size()
                               + arrival_room(*overlap, ppc, over_alloc));
    }
    else
    {
        dst.reserve(ppc * box.size() + arrival_room(box, ppc, over_alloc));
    }
}


// ppc particles per cell of box from fn(icell, id), id counting over the whole box (not per
//  cell). emplace_back finds each particle's tile (clamp-owned ghost cells too): tiled vectors
//  have no faster path, the lookup is their span's
template<auto type, typename Dst, typename Box_t>
void add_particles(Dst& dst, Box_t const& box, std::size_t const& ppc, auto&& fn)
{
    reserve(dst, box, ppc);

    std::size_t id = dst.size();
    damn::core::for_each_point(box, [&](auto const& bix) {
        for (std::size_t i = 0; i < ppc; ++i)
            dst.emplace_back(fn(*bix, id++));
    });

    dst.template on_appended<type>();
}


template<auto type, typename Src, typename Dst>
void append_particles(Src const& src, Dst& dst)
{
    using Appending
        = ParticlesAppender<Src::layout_mode, Src::alloc_mode, Dst::layout_mode, Dst::alloc_mode>;

    [[maybe_unused]] auto const count = [](Dst const& ps) -> std::size_t { return ps.size(); };
    DAMN_DEBUG_DO(std::size_t const old_size = count(dst);)

    std::string_view constexpr static FN_ID = "append_particles,";
    [[maybe_unused]] auto constexpr function_id
        = mkn::kul::join_string_views_v<FN_ID, Dst::type_id>;
    DAMN_LOG_SCOPE(3, function_id);

    // [0, end) over the source's slots: a chunked source's gaps are among them
    auto const end = [&]() -> std::size_t {
        if constexpr (requires { src.slots(); })
            return src.slots();
        else
            return src.size();
    }();
    Appending{0, end}.template operator()<type>(src, dst);

    assert(count(dst) == old_size + src.size());
}


} // namespace plamn::core


#endif /* PLAMN_CORE_DATA_PARTICLES_APPENDING_PARTICLES_APPENDING */
