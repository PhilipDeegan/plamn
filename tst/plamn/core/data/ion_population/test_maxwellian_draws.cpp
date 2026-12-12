// the Maxwellian initializer's draws: stream's are the std distributions' (libstdc++), counter's
//  a cell's particles drawn in any order are the same, and both give the Maxwellian's statistics

#include "plamn/core/data/ions/particle_initializers/maxwellian_particle_initializer.hpp"

#include "mkn/kul/random.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace plamn::core
{
namespace
{
    MaxwellianCell<3> cell_of(std::uint32_t const nppc, std::uint64_t const key = 0x1234)
    {
        return {{1, 2, 3}, {2., {1., -2., .5}, {.3, .7, 1.1}}, nppc, key};
    }

    // what load_maxwellian_cell appends
    struct Appended
    {
        void emplace_back(double const w, std::array<int, 3> const& c,
                          std::array<double, 3> const& d, std::array<double, 3> const& v)
        {
            weight.push_back(w);
            cell.push_back(c);
            delta.push_back(d);
            this->v.push_back(v);
        }
        std::vector<double> weight;
        std::vector<std::array<int, 3>> cell;
        std::vector<std::array<double, 3>> delta, v;
    };

    // a particle initializer's dict of strings, as maxwellian_draws_of reads it
    struct StringDict
    {
        struct Value
        {
            std::string s;
            template<typename T>
            T to() const
            {
                return s;
            }
        };
        bool contains(std::string const& k) const { return d.contains(k); }
        Value operator[](std::string const& k) const { return {d.at(k)}; }
        std::map<std::string, std::string> d;
    };
} // namespace


TEST(MaxwellianDraws, uniformDrawIsSplitMix64sNthNumber)
{
    std::uint64_t constexpr key = 0xfeedULL;
    mkn::kul::SplitMix64 gen{key};
    for (std::uint64_t n = 0; n < 100; ++n)
        EXPECT_EQ(uniform_draw(key, n), static_cast<double>(gen() >> 11) * 0x1.0p-53);
}

TEST(MaxwellianDraws, theStreamIsTheStdDistributions)
{
#if defined(__GLIBCXX__)
    auto const cell = cell_of(64);
    auto const& m   = cell.maxwellian;
    Appended out;
    load_maxwellian_cell(out, cell, MaxwellianDraws::stream);
    ASSERT_EQ(out.v.size(), 64u);
    // a loader of the same key with the std distributions: a fresh normal one per component
    mkn::kul::SplitMix64 gen{cell.key};
    std::uniform_real_distribution<double> delta{0, 1. - std::numeric_limits<double>::epsilon()};
    for (std::uint32_t p = 0; p < cell.nppc; ++p)
    {
        std::array<double, 3> v, d;
        for (std::size_t i = 0; i < 3; ++i)
            v[i] = std::normal_distribution<>{m.V[i], m.Vth[i]}(gen);
        for (auto& di : d)
            di = delta(gen);
        EXPECT_EQ(out.v[p], v);
        EXPECT_EQ(out.delta[p], d);
        EXPECT_EQ(out.weight[p], m.n / cell.nppc);
    }
#else
    GTEST_SKIP() << "the std distributions are libstdc++'s";
#endif
}

TEST(MaxwellianDraws, theDrawsAreReadFromTheDict)
{
    StringDict dict;
    EXPECT_EQ(maxwellian_draws_of(dict), MaxwellianDraws::stream);
    dict.d["draws"] = "counter";
    EXPECT_EQ(maxwellian_draws_of(dict), MaxwellianDraws::counter);
    dict.d["draws"] = "stream";
    EXPECT_EQ(maxwellian_draws_of(dict), MaxwellianDraws::stream);
    dict.d["draws"] = "polar";
    EXPECT_THROW(maxwellian_draws_of(dict), std::runtime_error);
}

TEST(MaxwellianDraws, aCellsParticlesAreTheSameInAnyOrder)
{
    auto const cell = cell_of(64);
    Appended out;
    load_maxwellian_cell(out, cell, MaxwellianDraws::counter);
    ASSERT_EQ(out.v.size(), 64u);
    for (std::uint32_t p = cell.nppc; p-- > 0;) // backwards
    {
        auto const d = maxwellian_particle(cell, p);
        EXPECT_EQ(d.v, out.v[p]);
        EXPECT_EQ(d.delta, out.delta[p]);
        EXPECT_EQ(out.weight[p], cell.maxwellian.n / cell.nppc);
        EXPECT_EQ(out.cell[p], cell.iCell);
    }
    EXPECT_NE(maxwellian_particle(cell_of(1, 0x1235), 0).v, out.v[0]); // another cell's stream
}

class MaxwellianDrawsStats : public ::testing::TestWithParam<MaxwellianDraws>
{
};

TEST_P(MaxwellianDrawsStats, theParticlesAreTheCellsMaxwellian)
{
    std::uint32_t constexpr N = 1 << 20;
    auto const cell           = cell_of(N);
    auto const& m             = cell.maxwellian;
    MaxwellianStream stream{mkn::kul::SplitMix64{cell.key}};
    std::array<double, 3> sum{}, sum2{}, delta_sum{};
    for (std::uint32_t p = 0; p < N; ++p)
    {
        auto const d = GetParam() == MaxwellianDraws::counter ? maxwellian_particle(cell, p)
                                                              : maxwellian_particle<3>(m, stream);
        for (std::size_t i = 0; i < 3; ++i)
        {
            ASSERT_GE(d.delta[i], 0.);
            ASSERT_LT(d.delta[i], 1. - std::numeric_limits<double>::epsilon() / 2);
            ASSERT_TRUE(std::isfinite(d.v[i]));
            sum[i] += d.v[i];
            sum2[i] += (d.v[i] - m.V[i]) * (d.v[i] - m.V[i]);
            delta_sum[i] += d.delta[i];
        }
    }
    for (std::size_t i = 0; i < 3; ++i)
    { // within 5 standard errors
        EXPECT_NEAR(sum[i] / N, m.V[i], 5 * m.Vth[i] / std::sqrt(N));
        EXPECT_NEAR(std::sqrt(sum2[i] / N), m.Vth[i], 5 * m.Vth[i] / std::sqrt(2. * N));
        EXPECT_NEAR(delta_sum[i] / N, .5, 5 * std::sqrt(1. / 12 / N));
    }
}

INSTANTIATE_TEST_SUITE_P(MaxwellianDraws, MaxwellianDrawsStats,
                         ::testing::Values(MaxwellianDraws::stream, MaxwellianDraws::counter));

TEST(MaxwellianDraws, aMagneticBasisRotatesTheVelocity)
{
    auto cell                = cell_of(8);
    cell.maxwellian.in_basis = true;
    localMagneticBasis({0., 0., 2.}, cell.maxwellian.basis);
    auto const plain = cell_of(8);
    for (std::uint32_t p = 0; p < 8; ++p)
    {
        auto const v = maxwellian_particle(cell, p).v, w = maxwellian_particle(plain, p).v;
        auto const rotated = basisTransform(cell.maxwellian.basis, w);
        for (std::size_t i = 0; i < 3; ++i) // contractions (FMA) differ in the last bits
            EXPECT_NEAR(v[i], rotated[i], 1e-14);
        EXPECT_NEAR(v[0] * v[0] + v[1] * v[1] + v[2] * v[2],
                    w[0] * w[0] + w[1] * w[1] + w[2] * w[2], 1e-12);
    }
}

} // namespace plamn::core


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
