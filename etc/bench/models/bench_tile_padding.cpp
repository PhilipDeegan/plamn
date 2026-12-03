// Fields of different centerings operated on together per tile, over a 3D level laid out by
//  LevelTileSet, for each tile padding (models/tile_padding.hpp): which layouts damn's padding
//  strategies (damn #110) should offer, and their defaults. One core. Per tile:
//   curl_x   Jx = d_y Bz - d_z By      Jx (dual, primal, primal), By (d, p, d), Bz (d, d, p)
//   to_dual  Ez = (n(k) + n(k + 1)) / 2  a primal moment onto the dual rows of Ez (p, p, d)
//   add      Ez += n at the same index: an elementwise op across centerings (n one longer along
//            z, its last value per row unread), four ways: a loop; mkn.avx UnSpan per row
//            (unaligned loads); per row scalar until both are aligned, then aligned
//            AsymmetricSpan (mkn.avx Grid's way); mkn.avx AsymmetricGrid over the tile (one index
//            for both: the same strides, Yee padding only)
//  and, flat over the level's slices (padding included, as level operations run):
//   scale    Bx, By, Bz *= a
//  Per case: the fastest of PLAMN_REPEATS (default 10) after one untimed call, in ms; the values
//  allocated for the six fields against packed; a checksum of Jx's and Ez's bits (the same for
//  every padding: the same values computed), and per add way whether its Ez is the loop's
//  (y / n, - when not run).
//
//   mkn build -p bench_tile_padding -a "-DNDEBUG -O3 -march=native" -x res/mkn/clang -g 0 -t 4 \
//     -w mkn.avx
//   taskset -c 2 ./bin/bench_tile_padding/plamn
//  PLAMN_BENCH_CASE=cache|dram for one level size only; tiles: DAMN_TILING_MAX_TILE_SIZE etc.

#include "plamn/core/data/grid/layout.hpp"
#include "plamn/core/models/quantities/quantity.hpp"

#include "plamn/models/level_tile_set.hpp"
#include "plamn/models/tile_padding.hpp"

#include "damn/core/geometry/box.hpp"

#if defined(MKN_WITH_MKN_AVX) // mkn -w mkn.avx: the add ways on avx lanes
#include "mkn/avx/grid.hpp"
#include "mkn/avx/span.hpp"
#include "mkn/avx/vector.hpp"
#endif
#include "mkn/kul/env.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace
{
using plamn::core::QtyCentering;
using plamn::models::LevelTileSet;
using plamn::models::TilePadding;
using plamn::models::TileShape;

std::size_t constexpr dim  = 3;
std::uint32_t constexpr gw = 2;
using Box_t                = damn::core::Box<int, dim>;
using Centering            = std::array<QtyCentering, dim>;
using Shape                = TileShape<dim>;

auto constexpr P = QtyCentering::primal;
auto constexpr D = QtyCentering::dual;

struct Free
{
    void operator()(double* p) const { std::free(p); }
};

// one field over the level: each patch's slice, 64 B aligned, one after the other
template<bool tiled>
struct LevelField
{
    LevelField(LevelTileSet<dim, tiled> const& set, Centering const& c)
        : centering{c}
    {
        std::size_t at = 0;
        for (std::size_t p = 0; p < set.patches(); ++p)
        {
            starts.push_back(at);
            at += (set.slice(c, p) + 7) / 8 * 8;
        }
        values = at;
        data.reset(static_cast<double*>(std::aligned_alloc(64, std::max<std::size_t>(at, 8) * 8)));
        std::fill_n(data.get(), values, 0.);
    }

    double* tile(LevelTileSet<dim, tiled> const& set, std::size_t const p, std::size_t const t)
    {
        return data.get() + starts[p] + set.offsets(centering, p)[t];
    }

    Centering centering;
    std::vector<std::size_t> starts;
    std::size_t values = 0;
    std::unique_ptr<double[], Free> data;
};

// smooth values of the node's global index (the same whatever the layout), padding left 0
template<bool tiled>
void fill(LevelTileSet<dim, tiled> const& set, LevelField<tiled>& f, double const phase)
{
    for (std::size_t p = 0; p < set.patches(); ++p)
        for (std::size_t t = 0; t < set.tiles(p).size(); ++t)
        {
            auto const box = set.tiles(p)[t];
            auto const s   = set.shape(f.centering, p, t);
            auto const st  = s.strides();
            double* v      = f.tile(set, p, t);
            for (std::uint32_t i = 0; i < s.shape[0]; ++i)
                for (std::uint32_t j = 0; j < s.shape[1]; ++j)
                    for (std::uint32_t k = 0; k < s.shape[2]; ++k)
                    {
                        double const x = box.lower[0] + static_cast<int>(i) - static_cast<int>(gw);
                        double const y = box.lower[1] + static_cast<int>(j) - static_cast<int>(gw);
                        double const z = box.lower[2] + static_cast<int>(k) - static_cast<int>(gw);
                        v[i * st[0] + j * st[1] + k]
                            = 1 + 0.5 * std::sin(0.11 * x + 0.07 * y + 0.13 * z + phase);
                    }
        }
}

__attribute__((noinline)) void curl_x(double* __restrict J, double const* __restrict By,
                                      double const* __restrict Bz, Shape const& sj, Shape const& sy,
                                      Shape const& sz)
{
    auto const tj = sj.strides(), ty = sy.strides(), tz = sz.strides();
    for (std::uint32_t i = 0; i < sj.shape[0]; ++i)
        for (std::uint32_t j = 1; j < sz.shape[1]; ++j)
        {
            double* jr       = J + i * tj[0] + j * tj[1];
            double const* z0 = Bz + i * tz[0] + j * tz[1];
            double const* z1 = z0 - tz[1];
            double const* y0 = By + i * ty[0] + j * ty[1];
            for (std::uint32_t k = 1; k < sy.shape[2]; ++k)
                jr[k] = (z0[k] - z1[k]) - (y0[k] - y0[k - 1]);
        }
}

__attribute__((noinline)) void to_dual(double* __restrict E, double const* __restrict n,
                                       Shape const& se, Shape const& sn)
{
    auto const te = se.strides(), tn = sn.strides();
    for (std::uint32_t i = 0; i < se.shape[0]; ++i)
        for (std::uint32_t j = 0; j < se.shape[1]; ++j)
        {
            double* er       = E + i * te[0] + j * te[1];
            double const* nr = n + i * tn[0] + j * tn[1];
            for (std::uint32_t k = 0; k < se.shape[2]; ++k)
                er[k] = 0.5 * (nr[k] + nr[k + 1]);
        }
}

__attribute__((noinline)) void scale(double* __restrict v, std::size_t const n, double const a)
{
    for (std::size_t i = 0; i < n; ++i)
        v[i] *= a;
}

// a row of Ez and of n at the same (i, j): each field's own strides
void per_row(double* E, double const* n, Shape const& se, Shape const& sn, auto&& fn)
{
    auto const te = se.strides(), tn = sn.strides();
    for (std::uint32_t i = 0; i < se.shape[0]; ++i)
        for (std::uint32_t j = 0; j < se.shape[1]; ++j)
            fn(E + i * te[0] + j * te[1], n + i * tn[0] + j * tn[1], se.shape[2]);
}

__attribute__((noinline)) void add_loop(double* E, double const* n, Shape const& se,
                                        Shape const& sn)
{
    per_row(E, n, se, sn, [](double* __restrict e, double const* __restrict v, std::uint32_t len) {
        for (std::uint32_t k = 0; k < len; ++k)
            e[k] += v[k];
    });
}

#if defined(MKN_WITH_MKN_AVX)
__attribute__((noinline)) void add_unspan(double* E, double const* n, Shape const& se,
                                          Shape const& sn)
{
    per_row(E, n, se, sn, [](double* e, double const* v, std::uint32_t len) {
        mkn::avx::UnSpan<double> row{e, len};
        // UnSpan<double const> does not compile as the right hand side (no friend access)
        row += mkn::avx::UnSpan<double>{const_cast<double*>(v), len};
    });
}

__attribute__((noinline)) void add_peel(double* E, double const* n, Shape const& se,
                                        Shape const& sn)
{
    per_row(E, n, se, sn, [](double* e, double const* v, std::uint32_t len) {
        std::uint32_t k = 0;
        for (; k < len and !(mkn::avx::is_aligned(e + k) and mkn::avx::is_aligned(v + k)); ++k)
            e[k] += v[k];
        if (k < len)
        {
            mkn::avx::AsymmetricSpan<double> row{e + k, len - k};
            row += mkn::avx::AsymmetricSpan<double const>{v + k, len - k};
        }
    });
}

// over the whole tile with Ez's pitches for both: only when n's strides are Ez's
__attribute__((noinline)) void add_grid(double* E, double const* n, Shape const& se)
{
    std::array<std::size_t, 3> const shape{se.pitch[2], se.pitch[1], se.pitch[0]}; // x fastest
    mkn::avx::AsymmetricGrid<double, 3> e{E, shape};
    mkn::avx::AsymmetricGrid<double const, 3> const v{n, shape};
    (e >> 0) += (v >> 0);
}
#endif

std::uint64_t bits_of(double const* v, Shape const& s, std::uint64_t h)
{
    auto const st = s.strides();
    for (std::uint32_t i = 0; i < s.shape[0]; ++i)
        for (std::uint32_t j = 0; j < s.shape[1]; ++j)
            for (std::uint32_t k = 0; k < s.shape[2]; ++k)
                h = std::rotl(h, 5) ^ std::bit_cast<std::uint64_t>(v[i * st[0] + j * st[1] + k]);
    return h;
}

struct Timing
{
    double min, median; // ms
};

Timing timed(std::size_t const repeats, auto&& fn)
{
    fn();
    std::vector<double> ms;
    for (std::size_t r = 0; r < repeats; ++r)
    {
        auto const t0 = std::chrono::steady_clock::now();
        fn();
        ms.push_back(
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count());
    }
    std::ranges::sort(ms);
    return {ms.front(), ms[ms.size() / 2]};
}

struct Named
{
    char const* name;
    TilePadding padding;
};

template<bool tiled>
void run(char const* label, std::vector<Box_t> const& patches, std::size_t const repeats)
{
    std::array const paddings{
        Named{"packed", {}},
        Named{"starts 64 B", {.align = 8}},
        Named{"yee", {.yee = true}},
        Named{"yee, starts 64 B", {.align = 8, .yee = true}},
        Named{"rows 64 B", {.align = 8, .row_align = 8}},
        Named{"yee, rows 64 B", {.align = 8, .yee = true, .row_align = 8}},
    };
    std::size_t packed_values = 0;
    for (auto const& [name, padding] : paddings)
    {
        LevelTileSet<dim, tiled> const set{patches, gw, padding};
        LevelField<tiled> Jx{set, {D, P, P}}, Bx{set, {P, D, D}}, By{set, {D, P, D}},
            Bz{set, {D, D, P}}, Ez{set, {P, P, D}}, n{set, {P, P, P}};
        fill(set, Bx, 0.1), fill(set, By, 0.2), fill(set, Bz, 0.3), fill(set, n, 0.4);

        auto const per_tile = [&](auto&& fn) {
            for (std::size_t p = 0; p < set.patches(); ++p)
                for (std::size_t t = 0; t < set.tiles(p).size(); ++t)
                    fn(p, t);
        };
        auto const curl = timed(repeats, [&] {
            per_tile([&](auto const p, auto const t) {
                curl_x(Jx.tile(set, p, t), By.tile(set, p, t), Bz.tile(set, p, t),
                       set.shape(Jx.centering, p, t), set.shape(By.centering, p, t),
                       set.shape(Bz.centering, p, t));
            });
        });
        auto const dual = timed(repeats, [&] {
            per_tile([&](auto const p, auto const t) {
                to_dual(Ez.tile(set, p, t), n.tile(set, p, t), set.shape(Ez.centering, p, t),
                        set.shape(n.centering, p, t));
            });
        });
        auto const flat = timed(repeats, [&] {
            for (auto* f : {&Bx, &By, &Bz})
                scale(f->data.get(), f->values, 1.0000001);
        });

        // Ez += n four ways, each from the same Ez (to_dual's), its result against the loop's
        bool const same_strides = [&] {
            bool same = true;
            per_tile([&](auto const p, auto const t) {
                auto const se = set.shape(Ez.centering, p, t), sn = set.shape(n.centering, p, t);
                same = same and se.strides() == sn.strides() and se.pitch[0] == sn.pitch[0];
            });
            return same;
        }();
        auto const add_with = [&](auto&& add) {
            per_tile([&](auto const p, auto const t) {
                add(Ez.tile(set, p, t), n.tile(set, p, t), set.shape(Ez.centering, p, t),
                    set.shape(n.centering, p, t));
            });
        };
        auto const add_bits = [&](auto&& add) {
            per_tile([&](auto const p, auto const t) {
                to_dual(Ez.tile(set, p, t), n.tile(set, p, t), set.shape(Ez.centering, p, t),
                        set.shape(n.centering, p, t));
            });
            add_with(add);
            std::uint64_t h = 0;
            per_tile([&](auto const p, auto const t) {
                h = bits_of(Ez.tile(set, p, t), set.shape(Ez.centering, p, t), h);
            });
            return h;
        };
        auto const grid
            = [](double* E, double const* v, Shape const& se, Shape const&) { add_grid(E, v, se); };
        std::array<double, 4> add_ms{};
        std::array<char, 4> add_ok{'-', '-', '-', '-'};
        std::uint64_t add_ref = 0;
        auto const add_case   = [&](std::size_t const i, auto&& add) {
            auto const h = add_bits(add);
            if (i == 0)
                add_ref = h;
            add_ok[i] = h == add_ref ? 'y' : 'n';
            add_ms[i] = timed(repeats, [&] { add_with(add); }).min;
        };
        add_case(0, add_loop);
#if defined(MKN_WITH_MKN_AVX)
        add_case(1, add_unspan);
#endif
#if defined(MKN_WITH_MKN_AVX)
        add_case(2, add_peel);
#endif
#if defined(MKN_WITH_MKN_AVX)
        if (same_strides)
            add_case(3, grid);
#endif

        // to_dual's Ez again for the checksum
        per_tile([&](auto const p, auto const t) {
            to_dual(Ez.tile(set, p, t), n.tile(set, p, t), set.shape(Ez.centering, p, t),
                    set.shape(n.centering, p, t));
        });
        std::uint64_t h = 0;
        per_tile([&](auto const p, auto const t) {
            h = bits_of(Jx.tile(set, p, t), set.shape(Jx.centering, p, t), h);
            h = bits_of(Ez.tile(set, p, t), set.shape(Ez.centering, p, t), h);
        });
        std::size_t const values
            = Jx.values + Bx.values + By.values + Bz.values + Ez.values + n.values;
        if (!packed_values)
            packed_values = values;

        std::size_t n_tiles = 0;
        for (std::size_t p = 0; p < set.patches(); ++p)
            n_tiles += set.tiles(p).size();
        std::printf("%-6s %-8s %6zu  %-17s %+6.1f %%  %8.3f %8.3f %8.3f  %8.3f %8.3f %8.3f ", label,
                    tiled ? "tiled" : "untiled", n_tiles, name,
                    100. * (static_cast<double>(values) / packed_values - 1), curl.min, dual.min,
                    flat.min, add_ms[0], add_ms[1], add_ms[2]);
        if (add_ok[3] != '-')
            std::printf("%8.3f", add_ms[3]);
        else
            std::printf("%8s", "-");
        std::printf("  %016llx %c%c%c%c\n", static_cast<unsigned long long>(h), add_ok[0],
                    add_ok[1], add_ok[2], add_ok[3]);
    }
}

std::vector<Box_t> level(std::size_t const n_patches, int const cells)
{
    std::vector<Box_t> patches;
    for (std::size_t p = 0; p < n_patches; ++p)
    {
        int const x = static_cast<int>(p) * cells;
        patches.push_back(Box_t{{x, 0, 0}, {x + cells - 1, cells - 1, cells - 1}});
    }
    return patches;
}

} // namespace

int main()
{
    std::size_t const repeats = mkn::kul::env::get_as("PLAMN_REPEATS", std::size_t{10});
    std::string const only    = mkn::kul::env::get_as("PLAMN_BENCH_CASE", std::string{});
    std::printf("%-6s %-8s %6s  %-17s %8s  %8s %8s %8s  %8s %8s %8s %8s  %-16s %s\n", "level",
                "tiles", "tiles", "padding", "values", "curl_x", "to_dual", "scale", "add",
                "unspan", "peel", "grid", "checksum", "add ok");
    struct Case
    {
        char const* name;
        std::size_t patches;
        int cells;
    };
    for (auto const& [name, patches, cells] :
         {Case{"cache", 4, 24},
          Case{"dram", 32, 64}}) // ~1 MB, ~500 MB for the six fields (past L3)
    {
        if (!only.empty() and only != name)
            continue;
        run<false>(name, level(patches, cells), repeats);
        run<true>(name, level(patches, cells), repeats);
    }
}
