#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_DEF_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_DEF_HPP

#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/data/tiles/tile_set_overlaps.hpp"
#include "plamn/core/models/quantities/hybrid_quantities.hpp"

#include "damn/core/data/tiles/tile_set_overlaps.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/geometry/range.hpp"
#include "damn/core/memory/allocators.hpp"

#include "mkn/kul/env.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

namespace plamn::core
{
enum class UpdaterMode : std::uint16_t { domain_only = 0, all };

// what one mover call does: doc/core/numerics/particles_synchronised_mover/
//  particles_synchronised_mover.md; without the sync the arrays stay as the push left them
struct MoveSpec
{
    bool copy    = false;
    bool deposit = false;
    bool sync    = true;
};

MoveSpec constexpr copy_spec{.copy = true, .deposit = true, .sync = false};

// how a mover runs: its backend (Any: the build's, damn's pools on the host; mkn: mkn.gpu
//  streams and kernels; Kokkos: later), and serial: a pooled mover then checks the pools run one
//  task at a time (synchronous, or 1 pool of 1 thread)
enum class ExecBackend : std::uint8_t { Any = 0, mkn, Kokkos };
struct ExecSpec
{
    ExecBackend backend = ExecBackend::Any;
    bool serial         = false;
};

// what a mover is for: its particles' layout and memory, how it runs
struct MoverSpec
{
    LayoutMode layout;
    damn::AllocatorMode alloc;
    ExecSpec exec{};
};

template<typename Particles_t>
MoverSpec constexpr mover_spec(ExecSpec const exec = {})
{
    return {Particles_t::layout_mode, Particles_t::alloc_mode, exec};
}

// a mover over an accessor's patches (a level's, or one patch's):
//  ParticlesSynchronisedMover<spec, Accessor_t>{accessor}.move_copy(boxings, dt) / .move(..):
//  doc/core/numerics/particles_synchronised_mover/particles_synchronised_mover.md
template<MoverSpec spec, typename Accessor_t>
class ParticlesSynchronisedMover;

// AoSMapped's mover runs its patches on the calling thread: the caller threads the patches (a
//  patch at a time, timed for the load balancing); the others thread them themselves
template<MoverSpec spec>
bool constexpr caller_threads_patches = spec.layout == LayoutMode::AoSMapped;

// a level's patch boxings by patch id: a std::unordered_map, or a level's kept context with
//  more than the boxings (device box lists: mkn_xyz::MultiBoris borrows them)
template<typename B>
concept PatchBoxings = requires(B const& b, std::string const& id) { b.at(id); };

// the layouts which place every particle after a push themselves (the push records the moves,
//  their own post push step applies them: synced_on_move): with spec's sync, no generic
//  post_move_sync (its whole array passes: partitions, deletions, moves by box). Not the per cell
//  arrays: AoSPCTS's push moves particles between cells but not out to the patch ghosts
//  (test_multi_updater's border moments fail without the generic step); AoSPC untested
template<MoveSpec spec, LayoutMode layout>
bool constexpr is_synced_on_move()
{
    return spec.sync and layout == LayoutMode::SoAChunked;
}

// how the device deposit after an in place push runs (Interpolating::on_tiles): a block per tile
//  of `warps` warps, each a contiguous share of the tile's particles (sorted: each warp on its own
//  cells). The default from PLAMN_DEPOSIT_WARPS, for a bootstrap probe of the local GPU to set
#ifndef PLAMN_DEPOSIT_WARPS
#define PLAMN_DEPOSIT_WARPS 1
#endif
struct DepositSpec
{
    std::uint8_t warps = PLAMN_DEPOSIT_WARPS;
};
static_assert(DepositSpec{}.warps >= 1 and DepositSpec{}.warps <= 32,
              "PLAMN_DEPOSIT_WARPS: 1 to 32 (a block of at most 1024 threads)");

template<MoveSpec spec>
void constexpr check_move_spec()
{
    static_assert(!spec.copy or (spec.deposit and !spec.sync),
                  "MoveSpec copy: the pushed copies are deposited, nothing to sync");
}

template<typename Layout>
struct UpdaterSelectionBoxing;
template<typename Selector_t, typename Layout>
struct UpdaterCellMapSelectionBoxing;

template<typename Updater_t, typename Layout>
constexpr auto* cellmapselection_boxing_impl()
{
    using Selector_t = Updater_t::Pusher::ParticleSelector;
    return static_cast<UpdaterCellMapSelectionBoxing<Selector_t, Layout>*>(0);
}

template<typename Updater_t, typename Layout>
constexpr auto* selection_boxing_impl()
{
    using enum LayoutMode;
    if constexpr (Updater_t::Particles_t::layout_mode == AoSMapped)
        return cellmapselection_boxing_impl<Updater_t, Layout>();
    else
        return static_cast<UpdaterSelectionBoxing<Layout>*>(0);
}



template<typename Layout>
struct UpdaterSelectionBoxing
{
    auto constexpr static partGhostWidth = Layout::options.particle_ghost_width;
    using Layout_t                       = Layout;
    using Box_t                          = damn::core::Box<int, Layout_t::dimension>;

    UpdaterSelectionBoxing(Layout_t const& layout_, std::vector<Box_t> const& nonLevelGhostBox_)
        : layout{layout_}
        , nonLevelGhostBox{nonLevelGhostBox_}
    {
    }

    Layout_t const layout;
    std::vector<Box_t> const nonLevelGhostBox;
    Box_t const domainBox = layout.cells;
    Box_t const ghostBox  = damn::core::grow(domainBox, partGhostWidth);

    // a particle belongs to this patch if and only if its cell is in the domain
    bool isOwned(auto const& cell) const { return isIn(cell, domainBox); }
};


template<typename Selector_t, typename Layout>
struct UpdaterCellMapSelectionBoxing : public UpdaterSelectionBoxing<Layout>
{
    auto constexpr static partGhostWidth = Layout::options.particle_ghost_width;
    using Layout_t                       = Layout;
    using Box_t                          = damn::core::Box<int, Layout_t::dimension>;
    using Super                          = UpdaterSelectionBoxing<Layout>;

    UpdaterCellMapSelectionBoxing(Layout_t const& layout_,
                                  std::vector<Box_t> const& nonLevelGhostBox_)
        : Super{layout_, nonLevelGhostBox_}
    {
    }

    Selector_t const noop = [](auto& particleRange) { return particleRange; };

    // lambda copy captures to detach from above references in case of class copy construct
    Selector_t const inOwnedDomain = [domainBox = Super::domainBox](auto& particleRange) {
        return particleRange.array().partition(
            particleRange, [&](auto const& cell) { return isIn(cell, domainBox); });
    };

    Selector_t const inGhostBox = [ghostBox = Super::ghostBox](auto& particleRange) {
        return particleRange.array().partition(
            particleRange, [&](auto const& cell) { return isIn(cell, ghostBox); });
    };

    Selector_t const inNonLevelGhostBox
        = [nonLevelGhostBox = Super::nonLevelGhostBox](auto& particleRange) {
              return particleRange.array().partition(
                  particleRange, [&](auto const& cell) { return isIn(cell, nonLevelGhostBox); });
          };

    // the level ghost layer: ghost cells no patch of the level covers (a level ghost pushed into
    //  another patch's cell is that patch's: kept here it would come back as a duplicate)
    Selector_t const inGhostLayer
        = [ghostBox = Super::ghostBox, domainBox = Super::domainBox,
           nonLevelGhostBox = Super::nonLevelGhostBox](auto& particleRange) {
              return particleRange.array().partition(particleRange, [&](auto const& cell) {
                  return isIn(cell, ghostBox) and !isIn(cell, domainBox)
                         and !isIn(damn::core::Point{cell}, nonLevelGhostBox);
              });
          };

    Selector_t const outsideGhostBox = [ghostBox = Super::ghostBox](auto& particleRange) {
        return particleRange.array().partition(
            particleRange, [&](auto const& cell) { return !isIn(cell, ghostBox); });
    };
};



template<typename Layout>
struct UpdaterTileSetSelectionBoxing : public UpdaterSelectionBoxing<Layout>
{
    auto constexpr static dimension      = Layout::dimension;
    auto constexpr static partGhostWidth = Layout::options.particle_ghost_width;
    using Layout_t                       = Layout;
    using Box_t                          = damn::core::Box<int, Layout_t::dimension>;
    using Super                          = UpdaterSelectionBoxing<Layout>;
    using BoxSpanSet_t                   = damn::core::TileBoxSpanSet<dimension>;
    using scalar_t                       = HybridQuantity::Scalar;


    UpdaterTileSetSelectionBoxing(Layout_t const& layout_,
                                  std::vector<Box_t> const& nonLevelGhostBox_)
        : Super{layout_, nonLevelGhostBox_}
    {
    }

    static std::size_t constexpr field_quantities_count()
    {
        if constexpr (dimension == 1)
            return 2;
        if constexpr (dimension == 2)
            return 4;
        if constexpr (dimension == 3)
            return 7; // no ALL DUAL!
    }

    auto static field_quantities(auto const& layout)
    {
        // for all primal/dual permutations -- 1 = primal / 0 = dual
        if constexpr (dimension == 1)
            return std::array<BoxSpanSet_t, field_quantities_count()>{
                make_nd_span_set_for_qty(layout, scalar_t::By), // 0
                make_nd_span_set_for_qty(layout, scalar_t::Bx), // 1
            };
        if constexpr (dimension == 2)
            return std::array<BoxSpanSet_t, field_quantities_count()>{
                make_nd_span_set_for_qty(layout, scalar_t::Bz), // 0 0
                make_nd_span_set_for_qty(layout, scalar_t::By), // 0 1
                make_nd_span_set_for_qty(layout, scalar_t::By), // 1 0
                make_nd_span_set_for_qty(layout, scalar_t::Vx), // 1 1
            };
        if constexpr (dimension == 3)
            return std::array<BoxSpanSet_t, field_quantities_count()>{
                make_nd_span_set_for_qty(layout, scalar_t::Bz), // 0 0 1
                make_nd_span_set_for_qty(layout, scalar_t::By), // 0 1 0
                make_nd_span_set_for_qty(layout, scalar_t::Bx), // 1 0 0
                make_nd_span_set_for_qty(layout, scalar_t::Ex), // 0 1 1
                make_nd_span_set_for_qty(layout, scalar_t::Ey), // 1 0 1
                make_nd_span_set_for_qty(layout, scalar_t::Ez), // 1 1 0
                make_nd_span_set_for_qty(layout, scalar_t::Vx), // 1 1 1
            };
    }


    // std::array<BoxSpanSet_t, field_quantities_count()> fieldings =
    // field_quantities(Super::layout); BoxSpanSet_t particles{make_nd_span_set_from(Super::layout,
    // [](auto const& layout) {
    //     return box_from_zero_to_upper_minus_one(
    //         *grow(layout.cells, Layout_t::nbrParticleGhosts()).shape().as_unsigned());
    // })};
};


// a patch's boxing for a mover of these particles
template<typename Particles_t, typename Layout_t>
using MoverBoxing_t = std::conditional_t<
    Particles_t::layout_mode == LayoutMode::AoSMapped,
    UpdaterCellMapSelectionBoxing<
        std::function<damn::core::IndexRange<Particles_t>(damn::core::IndexRange<Particles_t>&)>,
        Layout_t>,
    UpdaterSelectionBoxing<Layout_t>>;

// one patch's boxing as a PatchBoxings (whatever the id): a mover over one patch
template<typename Boxing_t>
struct OnePatchBoxings
{
    auto const& at(std::string const& /*id*/) const { return boxing; }

    Boxing_t const& boxing;
};

} // namespace plamn::core


// ###############################################

#if DAMN_HAVE_MKN_GPU || defined(_MKN_WITH_MKN_KUL_)
#include "mkn/kul/os.hpp"

namespace plamn::core::detail
{
auto static const timings_dir_str
    = mkn::kul::env::get_as("PLAMN_ASYNC_TIMES", std::string{".damn/async/multi_updater"});

static bool particles_synchronised_mover_io_setup = []() {
    mkn::kul::Dir timings{timings_dir_str};
    timings.mk();
    return true;
}();

} // namespace plamn::core::detail

#endif // DAMN_HAVE_MKN_GPU

// ###############################################


#endif // ION_UPDATER_DEF_HPP
