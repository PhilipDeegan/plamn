#include "plamn/core/def.hpp"
#include "plamn/core/models/options/mhd_options_def.hpp"

#include "plamn/models/mhd/resources.hpp"

#include "plamn/simulator/simulator_def.hpp"

#include "tst/plamn/core/data/grid/test_layout_fixtures.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::models
{
namespace
{
    auto constexpr opts = SimOpts{.dimension           = 2,
                                  .interp_order        = 0,
                                  .nbRefinedPart       = 0, // no hybrid: no split
                                  .reconstruction_type = MHDOpts::ReconstructionType::Linear,
                                  .slope_limiter_type  = MHDOpts::SlopeLimiterType::VanLeer,
                                  .riemann_solver_type = MHDOpts::RiemannSolverType::Rusanov};
    using Patch_t       = MHDPatch<opts>;
    using Layout_t      = Patch_t::Layout_t;

    // with the hybrid model too (interp order > 0): MHD levels under hybrid ones
    auto constexpr coupled_opts
        = SimOpts{.dimension           = 2,
                  .interp_order        = 1,
                  .reconstruction_type = MHDOpts::ReconstructionType::Linear,
                  .slope_limiter_type  = MHDOpts::SlopeLimiterType::VanLeer,
                  .riemann_solver_type = MHDOpts::RiemannSolverType::Rusanov};
    using CoupledPatch_t = MHDPatch<coupled_opts>;

    // a level of one patch: what keep_E_old's level copy walks
    template<typename Patch>
    struct OneLevel
    {
        Patch& patch;
        void per_patch(auto&& fn) { fn(patch); }
    };

    std::vector<std::string> resource_names(auto& patch)
    {
        std::vector<std::string> names;
        for_each_resource(patch,
                          [&](std::string_view const name, auto&) { names.emplace_back(name); });
        return names;
    }
} // namespace

TEST(MHDPatch, aStatePerSchemeStage)
{
    ::TestLayout<Layout_t> const layout{8};
    Patch_t patch{layout, 3};
    ASSERT_EQ(patch.states.size(), 3u);
    for (std::size_t s = 0; s < patch.states.size(); ++s)
    {
        auto& u = patch.states[s];
        EXPECT_EQ(u.rho.name(), Patch_t::state_name("rho", s));
        // the vector views write their own grids
        for (std::size_t c = 0; c < 3; ++c)
        {
            EXPECT_TRUE(u.rhoV[c].isUsable());
            EXPECT_EQ(u.B[c].data(), u.B.grids[c].data());
        }
    }
    EXPECT_EQ(patch.states[2].rhoV.grids[0].name(), "rhoV_s2_x");
    EXPECT_EQ(patch.E[1].data(), patch.E.grids[1].data());
}

TEST(MHDPatch, resourcesNamedOnce)
{
    ::TestLayout<Layout_t> const layout{8};
    Patch_t patch{layout, 2};
    auto const names = resource_names(patch);
    std::set<std::string> const unique{names.begin(), names.end()};
    EXPECT_EQ(unique.size(), names.size());
    // per state 3 scalars and 3 vectors, the old state's conservative 2 scalars and 2 vectors,
    //  E, per direction (2D) the step's and the summed rho, rhoV, Etot fluxes, the step's and
    //  the summed E
    EXPECT_EQ(names.size(), 2u * (3 + 3 * 3) + (2 + 2 * 3) + 3 + 2 * 2 * 5 + 2 * 3);
    for (auto const* name : {"rho", "rhoV_x", "B_z", "Etot", "V_y", "P", "rho_s1", "B_s1_x",
                             "rho_old", "rhoV_old_y", "B_old_z", "Etot_old", "E_x", "E_z",
                             "F_rho_butcher_y", "F_rhoV_sum_x_z", "butcherE_x", "E_sum_y"})
        EXPECT_TRUE(unique.contains(name)) << name;
    // no hybrid model in the build: no coupling storage at all
    EXPECT_FALSE(unique.contains("E_old_x"));
    static_assert(std::is_empty_v<decltype(std::declval<Patch_t&>().coupling)>);
}

// with both models, only the finest MHD level's patches (a hybrid level over them) hold E_old,
//  after the other grids: the others' grid tables are the same, only longer
TEST(MHDPatch, underHybridHoldsEOldLast)
{
    ::TestLayout<CoupledPatch_t::Layout_t> const layout{8};
    CoupledPatch_t patch{layout, 2};
    auto const plain = resource_names(patch);
    EXPECT_EQ(std::count(plain.begin(), plain.end(), "E_old_x"), 0);

    CoupledPatch_t under_patch{layout, 2, /*under_hybrid=*/true};
    auto const under = resource_names(under_patch);
    ASSERT_EQ(under.size(), plain.size() + 3);
    EXPECT_TRUE(std::equal(plain.begin(), plain.end(), under.begin()));
    EXPECT_EQ(under[plain.size()], "E_old_x");

    under_patch.E.grids[1].fill(2.5);
    keep_E_old<coupled_opts>(OneLevel<CoupledPatch_t>{under_patch});
    if (auto const& under = under_patch.coupling.under; !under)
        FAIL() << "no coupling storage under a hybrid level";
    else
        EXPECT_EQ(under->E_old.grids[1].data()[0], 2.5);
}

TEST(MHDPatch, patchesMadeApartSettledInTheLevelsSetsTheirViewsRebound)
{
    using Binding  = Patch_t::Binding;
    auto const box = [](int const x0, int const n) {
        return ::TestLayout<Layout_t>{damn::core::Box<int, 2>{{x0, 0}, {x0 + n - 1, n - 1}}};
    };
    // every value of every grid of the patch: as is (fill), or checked
    auto const value = [](std::size_t const p, std::size_t const k) { return p * 1e3 + k; };
    auto const fill  = [&](Patch_t& patch, std::size_t const p) {
        std::size_t k = 0;
        patch.for_each_grid([&](auto& g) { g.fill(value(p, k++)); });
    };
    auto const check = [&](Patch_t& patch, std::size_t const p) {
        std::size_t k = 0;
        patch.for_each_grid([&](auto& g) {
            auto const v = value(p, k++);
            EXPECT_TRUE(std::all_of(g.data(), g.data() + g.size(), [&](auto x) { return x == v; }))
                << g.name();
        });
    };

    std::vector const layouts{box(0, 8), box(8, 8), box(16, 8), box(24, 8)};
    auto const sets = Patch_t::make_sets(1, std::vector<Layout_t>(layouts.begin(), layouts.end()));
    std::vector<std::unique_ptr<Patch_t>> patches;
    for (std::size_t i = 0; i < layouts.size(); ++i)
    {
        patches.push_back(std::make_unique<Patch_t>(layouts[i], 1, false, Binding{sets, i}));
        fill(*patches.back(), i);
    }

    // a regrid: 0 and 2 dropped, a patch larger than either's space made apart, so the level
    //  packed when it is taken in
    patches.erase(patches.begin() + 2);
    patches.erase(patches.begin());
    auto const apart = Patch_t::make_sets(1, std::vector<Layout_t>{box(32, 11)});
    patches.push_back(std::make_unique<Patch_t>(box(32, 11), 1, false, Binding{apart, 0}));
    fill(*patches.back(), 9);
    auto const* moved = patches[1]->states[0].rho.data();

    Patch_t::Storage::settle(patches, sets, apart);
    for (auto const& patch : patches)
        EXPECT_EQ(patch->binding_.sets, sets);
    EXPECT_NE(patches[1]->states[0].rho.data(), moved); // packed down
    for (auto const& [i, p] : {std::pair{0, 1}, {1, 3}, {2, 9}})
    {
        auto& patch = *patches[i];
        check(patch, p);
        EXPECT_EQ(patch.states[0].rho.data(), sets->slice("rho", patch.binding_.index).data);
        for (std::size_t c = 0; c < 3; ++c) // the views over their grids
        {
            EXPECT_EQ(patch.states[0].B[c].data(), patch.states[0].B.grids[c].data());
            EXPECT_EQ(patch.E[c].data(), patch.E.grids[c].data());
        }
    }
}

} // namespace plamn::models

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
