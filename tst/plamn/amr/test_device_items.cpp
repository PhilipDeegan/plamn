// SoAChunked particles in unified memory leaving their patches: damn's device gather (as
//  columns, through plamn's device item hooks) gives what the host's gives

#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particle_iteration.hpp"
#include "plamn/core/data/particles/particles.hpp"

#include "plamn/amr/resources.hpp"

#include "damn/amr/copy.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/neighbours.hpp"
#include "damn/amr/topology.hpp"
#include "damn/core/data/clusters.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/memory/allocators.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#if DAMN_HAVE_GPU
namespace plamn::amr
{
namespace
{
    using Box2                 = damn::core::Box<int, 2>;
    std::uint32_t constexpr gw = 1;
    using enum core::LayoutMode;
    template<damn::AllocatorMode alloc, core::LayoutMode layout = SoAChunked>
    using Particles_t = core::Particles<core::ParticlesOptions{
        .dim = 2, .layout_mode = layout, .alloc_mode = alloc}>;
    using Device_t    = Particles_t<damn::AllocatorMode::GPU_UNIFIED>;
    using Host_t      = Particles_t<damn::AllocatorMode::CPU>; // every device layout's reference

    template<core::LayoutMode layout>
    bool constexpr device_items_both
        = damn::amr::DeviceItemSource<
              ParticleResource<Particles_t<damn::AllocatorMode::GPU_UNIFIED, layout>, gw>, 2>
          and damn::amr::DeviceItemDestination<
              ParticleResource<Particles_t<damn::AllocatorMode::GPU_UNIFIED, layout>, gw>, 2>;
    static_assert(device_items_both<SoAChunked> and device_items_both<SoAChunkedWinTS>);
    static_assert(!damn::amr::detail::OnDevice<ParticleResource<Host_t, gw>>);

    template<typename Device_t = amr::Device_t>
    struct PatchData
    {
        // tiling: the tiled arrays' (null: damn's default)
        explicit PatchData(Box2 const& cells, damn::core::TilingSpec const* const tiling = nullptr)
            : device_ghost{core::make_particles<Device_t>(cells, gw, tiling)}
            , device_domain{core::make_particles<Device_t>(cells, gw, tiling)}
            , host_ghost{core::make_particles<Host_t>(cells, gw, tiling)}
            , host_domain{core::make_particles<Host_t>(cells, gw, tiling)}
        {
        }
        Device_t device_ghost, device_domain;
        Host_t host_ghost, host_domain;
    };
    // the plans' geometry (by name): either side, the same boxes
    template<typename D>
    void for_each_resource(PatchData<D>& d, auto&& fn)
    {
        auto g = particle_resource<gw>(d.host_ghost);
        fn("patch_ghost", g);
        auto o = particle_resource<gw>(d.host_domain);
        fn("domain", o);
    }
    template<bool device, typename D = Device_t>
    struct Leaving
    {
        auto src(PatchData<D>& d) const
        {
            if constexpr (device)
                return particle_resource<gw>(d.device_ghost);
            else
                return particle_resource<gw>(d.host_ghost);
        }
        auto dst(PatchData<D>& d) const
        {
            if constexpr (device)
                return particle_resource<gw>(d.device_domain);
            else
                return particle_resource<gw>(d.host_domain);
        }
    };

    // a particle's values, real particles only (a chunks' gap has no weight), sorted
    std::vector<std::array<double, 9>> values(auto const& particles)
    {
        std::vector<std::array<double, 9>> out;
        core::for_each_particle(particles, [&](auto const& p) {
            if (p.weight() != 0)
                out.push_back({p.weight(), double(p.iCell()[0]), double(p.iCell()[1]), p.delta()[0],
                               p.delta()[1], p.v()[0], p.v()[1], p.v()[2], 0});
        });
        std::sort(out.begin(), out.end());
        return out;
    }
} // namespace

TEST(DeviceItems, leavingParticlesOnTheDeviceAreTheHosts)
{
    for (auto const periodic : {false, true})
    {
        damn::amr::Hierarchy<2> h;
        h.domain   = Box2{std::array{0, 0}, std::array{11, 7}};
        h.dx       = {.1, .1};
        h.periodic = {periodic, periodic};
        damn::amr::set_level(h, damn::amr::uniform_level_0(h, {4, 4}, 1));
        auto ld = damn::amr::allocate(h.levels[0], 0,
                                      [](auto const& patch) { return PatchData<>{patch.box}; });

        // per ghost cell outside its patch, as many particles as its row mod 3 (some none)
        damn::amr::for_each_patch(ld, [&](auto const& patch, auto& d) {
            damn::core::for_each_point(damn::core::grow(patch.box, int{gw}), [&](auto const& c) {
                if (isIn(c, patch.box))
                    return;
                for (int k = 0; k < ((c[1] % 3) + 3) % 3; ++k)
                {
                    core::Particle<2> p;
                    p.weight() = 1. + patch.id + .01 * k;
                    p.iCell()  = {c[0], c[1]};
                    p.delta()  = {.25, .5 + .1 * k};
                    p.v()      = {double(c[0]), double(c[1]), double(k)};
                    d.device_ghost.push_back(p);
                    d.host_ghost.push_back(p);
                }
            });
            d.device_ghost.sort();
            d.host_ghost.sort();
        });

        auto run = [&]<bool device>() { // plans of their own: a plan keeps its device table
            auto n = damn::amr::make_neighbours(h, 0, 0, damn::amr::single_node(), 3);
            damn::amr::copy(damn::amr::gather_leaving, n,
                            std::vector<damn::amr::ResourcePair>{{"patch_ghost", "domain"}}, ld,
                            std::array{Leaving<device>{}});
            for (auto const& [_, plan] : n.plans)
                EXPECT_EQ(static_cast<damn::amr::detail::ItemTable<2>*>(plan.device.get())->usable,
                          device);
        };
        run.template operator()<true>();
        run.template operator()<false>();

        std::size_t arrived = 0;
        damn::amr::for_each_patch(ld, [&](auto const& patch, auto& d) {
            auto const host = values(d.host_domain);
            EXPECT_EQ(values(d.device_domain), host) << periodic << " patch " << patch.id;
            EXPECT_TRUE(d.device_domain.sorted()) << patch.id;
            arrived += host.size();
        });
        EXPECT_GT(arrived, 0u);
    }
}

// tile sets (several tiles a patch) received by cluster (the sets' clusters: none, a patch, blocks
//  of 8 and 16 cells a side: 1 and 2 patches, all): the host's SoAChunked's particles, domains
//  holding some already (some chunks full, some with room)
TEST(DeviceItems, leavingTileSetsOnTheDeviceAreTheHosts)
{
    using Tiles_t = Particles_t<damn::AllocatorMode::GPU_UNIFIED, SoAChunkedWinTS>;
    // 8 cell patches: 2 tiles a side
    static auto const tiles_of_4
        = damn::core::TilingSpec::of<damn::core::TilingMode::greedy>({.max_tile_size = 4});
    using enum damn::core::ClustersMode;
    using damn::core::ClustersSpec;
    std::array<damn::core::ClustersSpec, 4> const specs{
        damn::core::ClustersSpec::of<patch>(), damn::core::ClustersSpec::of<blocks>({.cells = 8}),
        damn::core::ClustersSpec::of<blocks>({.cells = 16}), damn::core::ClustersSpec::of<all>()};
    for (std::size_t s = 0; s <= specs.size(); ++s)
    {
        damn::core::ClustersSpec const* const spec = s < specs.size() ? &specs[s] : nullptr;
        std::string const clusters
            = spec ? std::string{spec->name()}
                         + (spec->mode == blocks ? std::to_string(spec->get<blocks>().cells) : "")
                   : "none";
        damn::amr::Hierarchy<2> h;
        h.domain   = Box2{std::array{0, 0}, std::array{23, 15}};
        h.dx       = {.1, .1};
        h.periodic = {true, false};
        damn::amr::set_level(h, damn::amr::uniform_level_0(h, {8, 8}, 1));
        auto ld = damn::amr::allocate(h.levels[0], 0, [&](auto const& patch) {
            PatchData<Tiles_t> d{patch.box, &tiles_of_4};
            d.device_ghost.clusters = d.device_domain.clusters = spec;
            return d;
        });

        auto const particle = [](auto const& c, int const id, int const k) {
            core::Particle<2> p;
            p.weight() = 1. + id + .01 * k;
            p.iCell()  = {c[0], c[1]};
            p.delta()  = {.25, .5 + .1 * k};
            p.v()      = {double(c[0]), double(c[1]), double(k)};
            return p;
        };
        // ghost cells outside their patch as many as their row mod 3, domain cells their column
        //  mod 4 (some none)
        damn::amr::for_each_patch(ld, [&](auto const& patch, auto& d) {
            damn::core::for_each_point(damn::core::grow(patch.box, int{gw}), [&](auto const& c) {
                bool const in = isIn(c, patch.box);
                int const m   = in ? ((c[0] % 4) + 4) % 4 : ((c[1] % 3) + 3) % 3;
                for (int k = 0; k < m; ++k)
                {
                    auto const p = particle(c, patch.id, k + (in ? 10 : 0));
                    (in ? d.device_domain : d.device_ghost).push_back(p);
                    (in ? d.host_domain : d.host_ghost).push_back(p);
                }
            });
            for (auto* const a : {&d.device_ghost, &d.device_domain})
                a->sort();
            d.host_ghost.sort();
            d.host_domain.sort();
            EXPECT_GT(d.device_domain().size(), 1u) << "several tiles a patch";
        });

        auto run = [&]<bool device>() {
            auto n = damn::amr::make_neighbours(h, 0, 0, damn::amr::single_node(), 3);
            damn::amr::copy(damn::amr::gather_leaving, n,
                            std::vector<damn::amr::ResourcePair>{{"patch_ghost", "domain"}}, ld,
                            std::array{Leaving<device, Tiles_t>{}});
        };
        run.template operator()<true>();
        run.template operator()<false>();

        std::size_t arrived = 0;
        damn::amr::for_each_patch(ld, [&](auto const& patch, auto& d) {
            auto const host = values(d.host_domain);
            EXPECT_EQ(values(d.device_domain), host) << clusters << " patch " << patch.id;
            EXPECT_TRUE(d.device_domain.sorted()) << clusters << " patch " << patch.id;
            arrived += host.size();
        });
        EXPECT_GT(arrived, 0u);
    }
}

TEST(DeviceItems, unsortedSourcesThrow)
{
    damn::amr::Hierarchy<2> h;
    h.domain   = Box2{std::array{0, 0}, std::array{7, 7}};
    h.dx       = {.1, .1};
    h.periodic = {true, true};
    damn::amr::set_level(h, damn::amr::uniform_level_0(h, {4, 4}, 1));
    auto ld = damn::amr::allocate(h.levels[0], 0,
                                  [](auto const& patch) { return PatchData<>{patch.box}; });
    damn::amr::for_each_patch(ld, [&](auto const& patch, auto& d) {
        core::Particle<2> p;
        p.weight() = 1;
        p.iCell()  = {patch.box.lower[0] - 1, patch.box.lower[1]};
        d.device_ghost.push_back(p);
        d.device_ghost.resize(d.device_ghost.slots() + 1); // grown raw: not sorted since
    });
    auto n = damn::amr::make_neighbours(h, 0, 0, damn::amr::single_node(), 3);
    EXPECT_THROW(damn::amr::copy(damn::amr::gather_leaving, n,
                                 std::vector<damn::amr::ResourcePair>{{"patch_ghost", "domain"}},
                                 ld, std::array{Leaving<true>{}}),
                 std::runtime_error);
}

} // namespace plamn::amr
#endif // DAMN_HAVE_GPU


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
