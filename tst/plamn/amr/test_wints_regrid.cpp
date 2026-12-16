// SoAChunkedWinTS particles regridded (damn::amr::regrid): an old patch's last local transfer
//  adopts its tiles (cell_items::adopt_from -> TileSetVector::adopt), every particle reaching the
//  new patch owning its cell once (the reuse itself: test_soa_chunked_wints' adopt test; here a
//  reused array may lay itself out again into its second set of columns)

#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particle_iteration.hpp"
#include "plamn/core/data/particles/particles.hpp"

#include "plamn/amr/resources.hpp"

#include "damn/amr/hierarchy.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/regrid.hpp"
#include "damn/amr/topology.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"


#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace plamn::amr
{
namespace
{
    using Box2                 = damn::core::Box<int, 2>;
    std::uint32_t constexpr gw = 1;
    using Tiled_t              = core::Particles<core::ParticlesOptions{
        .dim = 2, .layout_mode = core::LayoutMode::SoAChunkedWinTS}>;

    // damn's tiler: at most 4 cells a side, several tiles a patch
    damn::core::TilingSpec const tiles_of_4
        = damn::core::TilingSpec::of<damn::core::TilingMode::greedy>({.max_tile_size = 4});

    struct PatchData
    {
        explicit PatchData(Box2 const& cells)
            : domain{core::make_particles<Tiled_t>(cells, gw, &tiles_of_4)}
        {
        }
        Tiled_t domain;
    };
    void for_each_resource(PatchData& d, auto&& fn)
    {
        auto r = particle_resource<gw>(d.domain);
        fn("domain", r);
    }

    // a particle a cell, its weight its id (never 0: a gap)
    double id(auto const& cell)
    {
        return 1. + cell[0] * 100 + cell[1];
    }

} // namespace


TEST(WinTSRegrid, everyParticleReachesItsNewPatchOnce)
{
    damn::amr::Hierarchy<2> h;
    h.domain = Box2{std::array{0, 0}, std::array{23, 15}};
    h.dx     = {.1, .1};
    damn::amr::set_level(h, damn::amr::uniform_level_0(h, {12, 8}, 1));
    auto ld = damn::amr::allocate(h.levels[0], 0,
                                  [](auto const& patch) { return PatchData{patch.box}; });
    damn::amr::for_each_patch(ld, [&](auto const& patch, auto& d) {
        damn::core::for_each_point(patch.box, [&](auto const& c) {
            core::Particle<2> p;
            p.weight() = id(c);
            p.iCell()  = {c[0], c[1]};
            p.delta()  = {.5, .5};
            d.domain.push_back(p);
        });
        d.domain.sort();
    });

    // new patches over other boxes: every old patch split between several new ones
    auto const new_level = damn::amr::uniform_level_0(h, {8, 8}, 1);
    auto const map       = damn::amr::make_regrid_map(h.levels[0], new_level, 0);
    ld = damn::amr::regrid(map, std::move(ld), [](auto const& p) { return PatchData{p.box}; });

    std::size_t seen = 0;
    std::vector<std::size_t> per_cell(h.domain.size(), 0); // the domain's cells, x-major
    damn::amr::for_each_patch(ld, [&](auto const& patch, auto& d) {
        core::for_each_particle(d.domain, [&](auto const& p) {
            if (p.weight() == 0)
                return; // a gap
            damn::core::Point<int, 2> const cell{p.iCell()[0], p.iCell()[1]};
            EXPECT_TRUE(isIn(cell, patch.box)) << "in its new patch";
            EXPECT_EQ(p.weight(), id(cell));
            ++per_cell[static_cast<std::size_t>(cell[0] * 16 + cell[1])];
            ++seen;
        });
    });
    EXPECT_EQ(seen, h.domain.size());
    for (std::size_t c = 0; c < per_cell.size(); ++c) // each once: none lost, none twice
        EXPECT_EQ(per_cell[c], 1u) << "cell " << c / 16 << "," << c % 16;
}

} // namespace plamn::amr


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
