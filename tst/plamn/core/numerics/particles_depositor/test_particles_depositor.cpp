// a level's domain deposit as one work graph (the graph workers running), the moments zeroed
//  first, gives each patch the moments its own deposit does, every interpolation order (host
//  SoAChunked, SoAChunkedWinTS: its tiles the boxes; deposits_on_graph)

#include "plamn/core/data/particles/appending/particles_appending.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/numerics/particles_depositor/particles_depositor.hpp"
#include "plamn/core/numerics/particles_synchronised_mover/movers/def_movers.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/amr/resources_manager/test_resources_manager_fixtures.hpp"
#include "tst/plamn/core/data/electromag/test_electromag_fixtures.hpp"
#include "tst/plamn/core/data/grid/test_layout_fixtures.hpp"
#include "tst/plamn/core/data/ion_population/test_ion_population_fixtures.hpp"
#include "tst/plamn/core/data/particles/test_particles.hpp"

#include "damn/core/exec/work_graph.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/memory/allocators.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <tuple>
#include <vector>

namespace plamn::core
{

template<std::size_t _dim, std::size_t _order, auto _layout_mode>
struct DepositParam
{
    auto constexpr static dim         = _dim;
    auto constexpr static order       = _order;
    auto constexpr static layout_mode = _layout_mode;
};

template<typename Param>
struct ParticlesDepositorTest : public ::testing::Test
{
    auto constexpr static dim  = Param::dim;
    auto constexpr static opts = SimOpts{
        .dimension = dim, .interp_order = Param::order, .layout_mode = Param::layout_mode};

    using CoreTypes   = PLAMN_Types<opts>::Hybrid;
    using Layout_t    = CoreTypes::Layout_t;
    using Ions_t      = UsableIons_t<opts>;
    using EM_t        = UsableElectromag<TensorFieldOptions<CoreTypes>{}>;
    using Patch_t     = test::HybridPatch<Ions_t, EM_t>;
    using Particles_t = Patch_t::Model_t::particles_type;
    using AoS_t       = ParticlesAoS<dim>;
    using Box_t       = damn::core::Box<int, dim>;

    // the level's patches, the first much heavier than the others: over a worker's share, cut
    ParticlesDepositorTest()
    {
        std::vector<Box_t> boxes;
        if constexpr (dim == 1)
            boxes = {Box_t{{0}, {47}}, Box_t{{48}, {63}}, Box_t{{64}, {111}}, Box_t{{112}, {127}}};
        else if constexpr (dim == 2)
            boxes = {Box_t{{0, 0}, {15, 15}}, Box_t{{16, 0}, {31, 15}}, Box_t{{0, 16}, {15, 31}},
                     Box_t{{16, 16}, {31, 31}}};
        else
            boxes = {Box_t{{0, 0, 0}, {7, 7, 7}}, Box_t{{8, 0, 0}, {15, 7, 7}},
                     Box_t{{0, 8, 0}, {7, 15, 7}}, Box_t{{8, 8, 0}, {15, 15, 7}}};
        patches.reserve(boxes.size());
        for (std::size_t i = 0; i < boxes.size(); ++i)
        {
            Layout_t const layout = *TestLayout<Layout_t>{boxes[i]};
            Ions_t ions{layout, "protons"};
            auto ps = make_particles<AoS_t>(layout);
            add_particles(ps, boxes[i], i == 0 ? 40 : 5);
            delta_disperse(ps, 1067 + static_cast<int>(i));
            vary_velocity(ps, -6, 6, 1067 + static_cast<int>(i));
            auto& domain = ions.populations[0].particles.domain_particles;
            append_particles<ParticleType::Domain>(ps, domain);
            domain.sort(); // its cells' ranges
            auto& patch = patches.emplace_back(layout, std::move(ions));
            patch.id    = std::to_string(i);
        }
    }

    // every patch's density and flux values
    std::vector<std::vector<double>> moments()
    {
        std::vector<std::vector<double>> out;
        for (auto& patch : patches)
        {
            auto& pop = *patch.model.state.ions.begin();
            auto& v   = out.emplace_back();
            auto add  = [&](auto const& field) { v.insert(v.end(), field.begin(), field.end()); };
            add(pop.particleDensity());
            for (std::size_t c = 0; c < 3; ++c)
                add(pop.flux()[c]);
        }
        return out;
    }

    std::vector<mkn::kul::aggregate_adapter<Patch_t>> patches;
};

using DepositPermutations_t = testing::Types<
    DepositParam<1, 1, LayoutMode::SoAChunked>, DepositParam<1, 2, LayoutMode::SoAChunked>,
    DepositParam<1, 3, LayoutMode::SoAChunked>, DepositParam<2, 1, LayoutMode::SoAChunked>,
    DepositParam<2, 2, LayoutMode::SoAChunked>, DepositParam<2, 3, LayoutMode::SoAChunked>,
    DepositParam<3, 1, LayoutMode::SoAChunked>, DepositParam<3, 2, LayoutMode::SoAChunked>,
    DepositParam<1, 1, LayoutMode::SoAChunkedWinTS>,
    DepositParam<2, 1, LayoutMode::SoAChunkedWinTS>,
    DepositParam<2, 2, LayoutMode::SoAChunkedWinTS>,
    DepositParam<3, 1, LayoutMode::SoAChunkedWinTS>>;

TYPED_TEST_SUITE(ParticlesDepositorTest, DepositPermutations_t, );

TYPED_TEST(ParticlesDepositorTest, graphDepositsAsEachPatchDoes)
{
    using Test_t              = TestFixture;
    auto constexpr static dim = Test_t::dim;
    using Particles_t         = Test_t::Particles_t;
    auto constexpr spec       = depositor_spec<Particles_t>();
    static_assert(deposits_on_graph<spec>);

    for (auto& patch : this->patches)
        deposit_domain<dim, Test_t::opts.interp_order>(patch.model.state.ions, patch.layout);
    auto const expected = this->moments();

    for (auto& patch : this->patches) // the depositor zeroes them
        for (auto& pop : patch.model.state.ions)
        {
            std::ranges::fill(pop.particleDensity(), 1.);
            for (std::size_t c = 0; c < 3; ++c)
                std::ranges::fill(pop.flux()[c], 1.);
        }
    auto& patches = this->patches;
    auto accessor = test::make_model_level_accessor(patches, [&](int const i) {
        return std::forward_as_tuple(patches[i].model.state.ions,
                                     patches[i].model.state.electromag);
    });
    ParticlesDepositor<spec, decltype(accessor)> depositor{accessor};
    depositor.template operator()<ParticleType::Domain>().join();
    ASSERT_EQ(depositor.seconds().size(), patches.size()); // on the graph

    auto const deposited = this->moments();
    ASSERT_EQ(deposited.size(), expected.size());
    for (std::size_t p = 0; p < expected.size(); ++p)
    {
        ASSERT_EQ(deposited[p].size(), expected[p].size());
        double const scale = *std::ranges::max_element(expected[p]);
        for (std::size_t i = 0; i < expected[p].size(); ++i) // summed in another order
            EXPECT_NEAR(deposited[p][i], expected[p][i], 1e-12 * scale)
                << "patch " << p << " value " << i;
    }
}

} // namespace plamn::core


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    try
    {
        damn::core::init_graph(3); // pieces of a patch at once
        return RUN_ALL_TESTS();
    }
    catch (std::exception const& e)
    {
        std::fputs(e.what(), stderr);
        std::fputs("\n", stderr);
    }
    catch (...)
    {
        std::fputs("unknown exception\n", stderr);
    }
    return 1;
}
