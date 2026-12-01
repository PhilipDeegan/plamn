#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_SOA_CHUNKED_SYNCING_MKN_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_SOA_CHUNKED_SYNCING_MKN_HPP

// SoAChunked in unified memory: the sync on the device, a kernel per array:
//  doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md

#include "plamn/core/data/field/field_tiles.hpp"
#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/data/particles/exporting/particles_exporting.hpp"
#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/particle_components.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/errors.hpp"
#include "plamn/core/numerics/boundary_condition/boundary_condition.hpp"
#include "plamn/core/numerics/interpolator/interpolating.hpp"
#include "plamn/core/numerics/interpolator/interpolator.hpp"
#include "plamn/core/numerics/moments/moments.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/moving/particles_moving.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/particles_synchronised_mover_def.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/syncing/detail/def_syncing.hpp"
#include "plamn/core/numerics/pusher/boris.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/geometry/range.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/operators.hpp"

#include "mkn/gpu.hpp"
#include "phlop/timing/scope.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core
{

namespace detail
{
    // PostMoveSyncCells' fates, for a kernel: the boxing's boxes copied into fixed arrays
    template<std::size_t dim>
    struct DeviceSyncCells
    {
        using Box_t                            = damn::core::Box<int, dim>;
        static constexpr std::size_t max_boxes = 64;

        Box_t domain, ghost;
        std::array<Box_t, max_boxes> non_level_ghost{};
        std::uint32_t n_non_level_ghost = 0;

        explicit DeviceSyncCells(auto const& boxing)
            : domain{boxing.domainBox}
            , ghost{boxing.ghostBox}
        {
            auto const copy = [](auto const& from, auto& to, std::uint32_t& n) {
                if (from.size() > max_boxes)
                    throw std::runtime_error("DeviceSyncCells: more boxes than max_boxes");
                for (auto const& b : from)
                    to[n++] = b;
            };
            copy(boxing.nonLevelGhostBox, non_level_ghost, n_non_level_ghost);
        }

        static bool in_any(auto const& p, auto const& boxes, std::uint32_t const n) DAMN_ALL
        {
            for (std::uint32_t i = 0; i < n; ++i)
                if (isIn(p, boxes[i]))
                    return true;
            return false;
        }
        bool owned(auto const& p) const DAMN_ALL { return isIn(p, domain); }
        bool to_patch_ghost(auto const& p) const DAMN_ALL
        {
            return isIn(p, domain) or in_any(p, non_level_ghost, n_non_level_ghost);
        }
        bool keep_level_ghost(auto const& p) const DAMN_ALL
        {
            return !isIn(p, domain) and isIn(p, ghost)
                   and !in_any(p, non_level_ghost, n_non_level_ghost);
        }
    };

    // a SoA array's columns as plain pointers (device copyable: no tuple), from its
    //  components (addresses only, nothing read on the host)
    template<std::size_t dim>
    struct ColumnPointers
    {
        double* weight;
        std::array<int*, dim> iCell;
        std::array<double*, dim> delta;
        std::array<double*, 3> v;

        static ColumnPointers of(auto& particles)
        {
            auto const c = core::components(particles);
            ColumnPointers p{};
            p.weight = &c.weight[0];
            for (std::size_t d = 0; d < dim; ++d)
            {
                p.iCell[d] = &c.iCell[d][0];
                p.delta[d] = &c.delta[d][0];
            }
            for (std::size_t d = 0; d < 3; ++d)
                p.v[d] = &c.v[d][0];
            return p;
        }

        // slot to of this = slot i of from
        void assign(std::size_t const to, ColumnPointers const& from,
                    std::size_t const i) const DAMN_ALL
        {
            weight[to] = from.weight[i];
            for (std::size_t d = 0; d < dim; ++d)
            {
                iCell[d][to] = from.iCell[d][i];
                delta[d][to] = from.delta[d][i];
            }
            for (std::size_t d = 0; d < 3; ++d)
                v[d][to] = from.v[d][i];
        }
    };

    // a slot's fate after a push: stays, moves (to the first or second destination), or deleted
    enum class Fate : chunk_offset_t { stays = 0, first = 1, second = 2, deleted = 3 };

    // src's particles by fate(cell) on the device: those moving appended to first / second (in no
    //  particular order), those moving or deleted weight 0 in src (the following sort drops them)
    template<typename Particles_t>
    void move_by_fate(Particles_t& src, auto const fate, Particles_t* const first,
                      Particles_t* const second)
    {
        static constexpr auto dim = Particles_t::dimension;
        using Op            = damn::core::Operators<chunk_offset_t, /*atomic=*/true, /*GPU=*/true>;
        std::size_t const n = src.size();
        if (n == 0)
            return;
        src.slots_.resize(n, /*copy=*/false);
        src.counts_.resize(6, /*copy=*/false);
        auto* const fates  = src.slots_.data();
        auto* const counts = src.counts_.data(); // [1], [2]: movers; [4], [5]: cursors
        auto const columns = [](auto& ps) { return ColumnPointers<dim>::of(ps); };
        auto const s       = columns(src);
        auto const* weight = s.weight;
        damn::kernel::launch(6, [=] DAMN_ALL() mutable { counts[damn::kernel::idx()] = 0; });
        damn::kernel::launch(n, [=] DAMN_ALL() mutable {
            auto const i = damn::kernel::idx();
            if (weight[i] == 0) // a gap
            {
                fates[i] = static_cast<chunk_offset_t>(Fate::stays);
                return;
            }
            damn::core::Point<int, dim> cell;
            for (std::size_t d = 0; d < dim; ++d)
                cell[d] = s.iCell[d][i];
            auto const f = static_cast<chunk_offset_t>(fate(cell));
            fates[i]     = f;
            if (f == 1 or f == 2)
                Op{counts[f]}.increment_return_old();
        });
        // a memcpy, not a host read: a host fault on counts unmaps src's columns from the device,
        //  the next kernel faults them back (~0.7 ms at 1e5 particles)
        std::array<chunk_offset_t, 2> movers{};
        mkn::gpu::take(counts + 1, movers.data(), 2);
        std::size_t const n_first = movers[0], n_second = movers[1];
        auto const grow = [](Particles_t* const dst, std::size_t const k) {
            std::size_t const offset = dst ? dst->size() : 0;
            if (dst and k)
                dst->resize(offset + k);
            return offset;
        };
        std::size_t const off_first = grow(first, n_first), off_second = grow(second, n_second);
        auto const f1 = columns(first ? *first : src), f2 = columns(second ? *second : src);
        damn::kernel::launch(n, [=] DAMN_ALL() mutable {
            auto const i = damn::kernel::idx();
            auto const f = fates[i];
            if (f == static_cast<chunk_offset_t>(Fate::stays))
                return;
            if (f == 1 or f == 2)
            {
                auto const slot = Op{counts[3 + f]}.increment_return_old();
                auto const to   = (f == 1 ? off_first : off_second) + slot;
                (f == 1 ? f1 : f2).assign(to, s, i);
            }
            s.weight[i] = 0; // moved or deleted: dropped by the sort
        });
    }
} // namespace detail

// on the device (no host access to the particles): one kernel per array classifies its slots by
//  cell (PostMoveSyncCells' rules), the movers appended to their array, the rest left as gaps for
//  the following sort (on_moved) to drop
template<typename Particles_t>
    requires(Particles_t::layout_mode == LayoutMode::SoAChunked
             and Particles_t::alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
void synced_on_move(Particles_t& domain, Particles_t& patchGhost, Particles_t& levelGhost,
                    auto const& boxing)
{
    using detail::Fate;
    detail::DeviceSyncCells<Particles_t::dimension> const cells{boxing};
    // the domain's: owned stay, else to the patch ghosts or deleted
    detail::move_by_fate(
        domain,
        [=] DAMN_ALL(auto const& p) {
            return cells.owned(p) ? Fate::stays
                                  : (cells.to_patch_ghost(p) ? Fate::first : Fate::deleted);
        },
        &patchGhost, static_cast<Particles_t*>(nullptr));
    // the level ghosts': owned to the domain, still in the level ghost layer stay, else to the
    //  patch ghosts or deleted
    detail::move_by_fate(
        levelGhost,
        [=] DAMN_ALL(auto const& p) {
            if (cells.owned(p))
                return Fate::second;
            if (cells.keep_level_ghost(p))
                return Fate::stays;
            return cells.to_patch_ghost(p) ? Fate::first : Fate::deleted;
        },
        &patchGhost, &domain);
}

} // namespace plamn::core

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_SYNCING_DETAIL_SOA_CHUNKED_SYNCING_MKN_HPP
