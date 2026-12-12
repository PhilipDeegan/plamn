#ifndef PLAMN_FLUID_PARTICLE_INITIALIZER_HPP
#define PLAMN_FLUID_PARTICLE_INITIALIZER_HPP

#include "plamn/initializer/data_provider.hpp"

#include "plamn/core/data/grid/coordinates.hpp"
#include "plamn/core/data/ions/particle_initializers/maxwellian_def.hpp"
#include "plamn/core/data/ions/particle_initializers/particle_initializer.hpp"
#include "plamn/core/data/particles/appending/particles_appending.hpp"
#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/mutators/chunked/on_device.hpp"
#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/models/quantities/quantity.hpp"

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/math/random.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/operators.hpp"
#include "damn/core/memory/scratch.hpp"
#include "damn/core/memory/span.hpp"

#include "mkn/kul/random.hpp"
#include "mkn/kul/span.hpp"
#include "mkn/kul/std/array.hpp"
#include "phlop/timing/scope.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core
{
enum class Basis { Magnetic, Cartesian };


// a cell's Maxwellian: its density, bulk and thermal velocities, and the frame its velocities
//  are drawn in (in_basis: basis's, its rows the frame's axes; else Cartesian)
struct Maxwellian
{
    double n;
    std::array<double, 3> V, Vth;
    bool in_basis = false;
    std::array<std::array<double, 3>, 3> basis{};
};

// one cell's particles to draw: nppc of weight n / nppc from its Maxwellian, from the stream
//  keyed by key (a cell's damn::core::cell_key: the same particles whichever patch or rank
//  loads the cell)
template<std::size_t dim>
struct MaxwellianCell
{
    std::array<int, dim> iCell;
    Maxwellian maxwellian;
    std::uint32_t nppc;
    std::uint64_t key;
};

// how a cell's particles are drawn from its stream (MaxwellianCell::key):
//  stream:  in order from a SplitMix64 seeded with the key, each number as libstdc++'s
//           std::normal_distribution (a fresh one per velocity component) and
//           std::uniform_real_distribution make them (MaxwellianStream), a cell's particles one
//           after the other: the particles of a loader drawing the same keys with those
//  counter: counter_draws<dim> numbers a particle at its own place in the stream (Box-Muller
//           normals): any particle drawn on its own, a cell's at once (a lane each)
enum class MaxwellianDraws : std::uint8_t { stream, counter };

// a population's draws from its particle initializer's dict ("draws": stream or counter), stream
//  if not given
MaxwellianDraws maxwellian_draws_of(auto const& dict)
{
    if (!dict.contains("draws"))
        return MaxwellianDraws::stream;
    auto const name = dict["draws"].template to<std::string>();
    if (name == "stream")
        return MaxwellianDraws::stream;
    if (name == "counter")
        return MaxwellianDraws::counter;
    throw std::runtime_error("maxwellian draws: stream or counter, not " + name);
}

// MaxwellianDraws::counter's numbers a particle: as many for every particle, so particle p's are
//  found directly (the n-th number of SplitMix64 from key is mix(key + (n + 1) * golden_gamma)):
//  four uniforms for the velocity (Box-Muller, two normals a pair, the fourth unused), then one
//  per delta
template<std::size_t dim>
std::uint32_t constexpr counter_draws = 4 + dim;

// the n-th uniform in [0, 1) of the stream keyed by key: its number's top 53 bits
MKN_KUL_FN_SIG_ALL_RET inline double uniform_draw(std::uint64_t const key, std::uint64_t const n)
{
    return static_cast<double>(mkn::kul::splitmix64_mix(key + (n + 1) * mkn::kul::golden_gamma)
                               >> 11)
           * 0x1.0p-53;
}

// a delta's uniform in [0, 1) scaled to [0, 1 - epsilon)
double constexpr maxwellian_delta_scale = 1. - std::numeric_limits<double>::epsilon();

// MaxwellianDraws::stream's numbers, from the cell's SplitMix64 in order: a uniform as
//  libstdc++'s generate_canonical<double, 53> makes it (one 64-bit number scaled by 2^-64, kept
//  below 1), a normal as its normal_distribution (Marsaglia's polar method: the second of an
//  accepted pair, the first unused as a fresh distribution's saved value would be)
struct MaxwellianStream
{
    mkn::kul::SplitMix64 bits;

    MKN_KUL_FN_SIG_ALL_RET double uniform()
    {
        double const u = static_cast<double>(bits()) * 0x1.0p-64;
        return u < 1. ? u : 0x1.fffffffffffffp-1; // rounded up to 1: the largest below it
    }

    MKN_KUL_FN_SIG_ALL_RET double normal()
    {
        double x, y, r2;
        do
        {
            x  = 2. * uniform() - 1.;
            y  = 2. * uniform() - 1.;
            r2 = x * x + y * y;
        } while (r2 > 1. or r2 == 0.);
        return y * std::sqrt(-2 * std::log(r2) / r2);
    }
};

template<std::size_t dim>
struct MaxwellianDraw
{
    std::array<double, dim> delta;
    std::array<double, 3> v;
};

// the Maxwellian's velocity from three standard normals z (z * Vth + V, as normal_distribution
//  scales them), in its frame
MKN_KUL_FN_SIG_ALL_RET inline std::array<double, 3>
maxwellian_velocity(Maxwellian const& m, std::array<double, 3> const& z)
{
    std::array<double, 3> v;
    for (std::size_t i = 0; i < 3; ++i)
        v[i] = z[i] * m.Vth[i] + m.V[i];
    return m.in_basis ? basisTransform(m.basis, v) : v;
}

// particle p of cell (MaxwellianDraws::counter): its velocity from Box-Muller normals, its delta
//  uniform in [0, 1 - epsilon)
template<std::size_t dim>
MKN_KUL_FN_SIG_ALL_RET MaxwellianDraw<dim> maxwellian_particle(MaxwellianCell<dim> const& cell,
                                                               std::uint32_t const p)
{
    auto const first = std::uint64_t{p} * counter_draws<dim>;
    auto const u     = [&](std::uint32_t const i) { return uniform_draw(cell.key, first + i); };
    // 1 - u in (0, 1]: the log finite
    auto const r0 = std::sqrt(-2. * std::log(1. - u(0))), t0 = 2. * std::numbers::pi * u(1);
    auto const r1 = std::sqrt(-2. * std::log(1. - u(2))), t1 = 2. * std::numbers::pi * u(3);

    MaxwellianDraw<dim> d;
    d.v = maxwellian_velocity(cell.maxwellian,
                              {r0 * std::cos(t0), r0 * std::sin(t0), r1 * std::cos(t1)});
    for (std::uint32_t i = 0; i < dim; ++i)
        d.delta[i] = u(4 + i) * maxwellian_delta_scale;
    return d;
}

// the next particle of a cell's stream (MaxwellianDraws::stream): three normals, then a uniform
//  per delta
template<std::size_t dim>
MKN_KUL_FN_SIG_ALL_RET MaxwellianDraw<dim> maxwellian_particle(Maxwellian const& m,
                                                               MaxwellianStream& stream)
{
    std::array<double, 3> z;
    for (auto& zi : z)
        zi = stream.normal();
    MaxwellianDraw<dim> d;
    d.v = maxwellian_velocity(m, z);
    for (std::uint32_t i = 0; i < dim; ++i)
        d.delta[i] = stream.uniform() * maxwellian_delta_scale;
    return d;
}

// cell's particles appended to out (emplace_back(weight, iCell, delta, v)), drawn as draws says
template<std::size_t dim>
void load_maxwellian_cell(auto& out, MaxwellianCell<dim> const& cell,
                          MaxwellianDraws const draws = MaxwellianDraws::stream)
{
    double const weight = cell.maxwellian.n / cell.nppc;
    auto const append = [&](auto const& d) { out.emplace_back(weight, cell.iCell, d.delta, d.v); };
    if (draws == MaxwellianDraws::counter)
        for (std::uint32_t p = 0; p < cell.nppc; ++p)
            append(maxwellian_particle(cell, p));
    else
    {
        MaxwellianStream stream{mkn::kul::SplitMix64{cell.key}};
        for (std::uint32_t p = 0; p < cell.nppc; ++p)
            append(maxwellian_particle<dim>(cell.maxwellian, stream));
    }
}

// a drawn particle of cell into slot of a SoAChunked array's device columns
template<std::size_t dim>
MKN_KUL_FN_SIG_ALL void write_maxwellian(auto const& to, std::size_t const slot,
                                         MaxwellianCell<dim> const& cell,
                                         MaxwellianDraw<dim> const& d)
{
    to.weight[slot] = cell.maxwellian.n / cell.nppc;
    for (std::size_t i = 0; i < dim; ++i)
        to.delta[i][slot] = d.delta[i];
    for (std::size_t i = 0; i < 3; ++i)
        to.v[i][slot] = d.v[i];
}

// GPU_UNIFIED SoAChunked arrays' particles are drawn on the device (load_maxwellian_cells)
template<typename Particles_t>
bool constexpr maxwellian_on_device
    = Particles_t::layout_mode == LayoutMode::SoAChunked
      and Particles_t::alloc_mode == damn::AllocatorMode::GPU_UNIFIED;

// cells' particles (every cell its own) into particles, drawn as draws says: on the device for
//  GPU_UNIFIED SoAChunked (the cells copied over, each cell's particles drawn straight into its
//  chunk's room: counter a lane a particle, stream a thread a cell), else a cell at a time (room
//  reserved first: load_maxwellian_cell appends)
template<typename Particles_t, std::size_t dim>
void load_maxwellian_cells(Particles_t& particles, std::span<MaxwellianCell<dim> const> const cells,
                           MaxwellianDraws const draws = MaxwellianDraws::stream)
{
    if constexpr (maxwellian_on_device<Particles_t>)
    {
        auto constexpr static alloc_mode = Particles_t::alloc_mode;
        auto const m                     = cells.size();
        damn::core::Scratch<MaxwellianCell<dim>, alloc_mode> on_device{m};
        damn::core::mem::copy<alloc_mode>(on_device.data(), cells.data(), m);
        damn::core::Scratch<chunk_offset_t> keys{m};
        damn::core::Scratch<chunk_offset_t, alloc_mode> keys_on_device{m};
        std::size_t total = 0;
        auto const shell  = particles.shell();
        for (std::size_t j = 0; j < m; ++j)
        {
            keys.data()[j] = static_cast<chunk_offset_t>(
                Chunks<dim>::flat(shell, damn::core::Point<int, dim>{cells[j].iCell}));
            total += cells[j].nppc;
        }
        damn::core::mem::copy<alloc_mode>(keys_on_device.data(), keys.data(), m);
        auto const* const cs = on_device.data();
        auto const* const ks = keys_on_device.data();
        auto const key_at    = [=] DAMN_ALL(std::size_t const j) { return ks[j]; };
        auto const count_at  = [=] DAMN_ALL(std::size_t const j) { return cs[j].nppc; };
        if (draws == MaxwellianDraws::counter)
            chunked::append_cells_on_device(
                particles,
                chunked::AppendCells{m, total, key_at, count_at,
                                     [=] DAMN_ALL(auto const& to, std::size_t const slot,
                                                  std::size_t const j, std::size_t const p) {
                                         auto const& cell = cs[j];
                                         write_maxwellian(to, slot, cell,
                                                          maxwellian_particle(
                                                              cell, static_cast<std::uint32_t>(p)));
                                     }});
        else
            chunked::append_cells_in_order_on_device(
                particles,
                chunked::AppendCells{
                    m, total, key_at, count_at,
                    [=] DAMN_ALL(auto const& to, auto const& slot_at, std::size_t const j) {
                        auto const& cell = cs[j];
                        MaxwellianStream stream{mkn::kul::SplitMix64{cell.key}};
                        for (std::uint32_t p = 0; p < cell.nppc; ++p)
                            write_maxwellian(to, slot_at(p), cell,
                                             maxwellian_particle<dim>(cell.maxwellian, stream));
                    }});
    }
    else
        for (auto const& cell : cells)
            load_maxwellian_cell(particles, cell, draws);
}

// a Maxwellian initializer's profiles, functions of the cells' coordinates (magneticField read for
//  Basis::Magnetic only)
struct MaxwellianProfiles
{
    using Function = plamn::initializer::InitFunction;
    Function density;
    std::array<Function, 3> bulkVelocity, thermalVelocity;
    std::array<Function, 3> magneticField{};
};

// how a population's particles are loaded: nppc in each cell whose density (with densityBackground,
//  the density's constant part, added) is at least densityCutOff, from streams keyed by seed
//  (std::random_device's if none), populationName, the level and the cell, drawn as draws says,
//  in basis; overAlloc: the arrays' room for arrivals (the layout's default if none)
struct MaxwellianSpec
{
    std::uint32_t nppc;
    std::optional<std::size_t> seed{};
    Basis basis              = Basis::Cartesian;
    double densityCutOff     = 1e-5;
    double densityBackground = 0.;
    std::string populationName{};
    std::optional<double> overAlloc{};
    MaxwellianDraws draws = MaxwellianDraws::stream;
};

class MaxwellianInitFunctions
{
public:
    template<typename FunctionArray>
    MaxwellianInitFunctions(auto& density, FunctionArray& bulkVelocity,
                            FunctionArray& thermalVelocity, FunctionArray& magneticField,
                            auto const& basis, auto const& xyz)
        : _n{density(xyz)}

    {
        for (std::uint32_t i = 0; i < 3; i++)
        {
            _V[i]   = bulkVelocity[i](xyz);
            _Vth[i] = thermalVelocity[i](xyz);
        }
        if (basis == Basis::Magnetic)
            for (std::uint32_t i = 0; i < 3; i++)
                _B[i] = magneticField[i](xyz);
    }

    MKN_KUL_FN_SIG_RET std::array<double const*, 3> B() const { return ptrs(_B); }

    MKN_KUL_FN_SIG_RET auto operator()() const
    {
        return std::make_tuple(_n->data(), ptrs(_V), ptrs(_Vth));
    }

private:
    MKN_KUL_FN_SIG_RET std::array<double const*, 3>
    ptrs(std::array<std::shared_ptr<mkn::kul::Span<double, damn::core::default_span_size_t>>,
                    3> const& v) const
    {
        return {v[0]->data(), v[1]->data(), v[2]->data()};
    }

    std::shared_ptr<mkn::kul::Span<double, damn::core::default_span_size_t>> const _n, _ppc;
    std::array<std::shared_ptr<mkn::kul::Span<double, damn::core::default_span_size_t>>, 3> _B, _V,
        _Vth;
};


/** @brief a MaxwellianParticleInitializer is a ParticleInitializer that loads particles from a
 * local Maxwellian distribution given density, bulk velocity and thermal velocity profiles.
 *
 * Each cell draws its particles from its own generator, keyed by (seed, population name, level,
 * global AMR cell index), so a seeded load does not depend on the patch tiling, the number of
 * MPI ranks or the load balancing. Without a seed, the key base is drawn from std::random_device.
 * The draws are plamn's own (MaxwellianDraws), so a seed gives the same particles with any
 * standard library; on the device to the last bits of the math functions.
 */
template<typename Particles, typename Layout>
class MaxwellianParticleInitializer : public ParticleInitializer<Particles, Layout>
{
public:
    static constexpr auto dimension = Layout::dimension;
    using InputFunction             = plamn::initializer::InitFunction;

    MaxwellianParticleInitializer(MaxwellianProfiles const& profiles, MaxwellianSpec const& spec)
        : density_{profiles.density}
        , bulkVelocity_{profiles.bulkVelocity}
        , thermalVelocity_{profiles.thermalVelocity}
        , magneticField_{profiles.magneticField}
        , densityCutOff_{spec.densityCutOff}
        , nbrParticlePerCell_{spec.nppc}
        , basis_{spec.basis}
        , rngSeed_{spec.seed}
        , populationKey_{mkn::kul::fnv1a64(spec.populationName)}
        , over_alloc_factor_{spec.overAlloc.value_or(over_alloc_fraction<Particles::layout_mode>())}
        , draws_{spec.draws}
        , densityBackground_{spec.densityBackground}
    {
        if (!std::isfinite(over_alloc_factor_) or over_alloc_factor_ < 0)
            throw std::runtime_error("over_alloc_factor must be finite and non-negative");
    }


    /**
     * @brief load particles in a Particles in a domain defined by the given layout
     */
    void loadParticles(Particles& particles, Layout const& layout) const override;

    // nbrParticlePerCell for each cell whose density is at least the cutoff, as loadParticles;
    //  a background at least the cutoff populates every cell, nothing to sample
    MKN_KUL_FN_SIG_RET std::size_t nbrParticles(Layout const& layout) const override;


    virtual ~MaxwellianParticleInitializer() = default;


    MKN_KUL_FN_SIG_RET static std::uint64_t baseSeed(std::optional<std::size_t> const& seed)
    {
        if (seed.has_value())
            return *seed;
        std::random_device randSeed;
        return (std::uint64_t{randSeed()} << 32) ^ std::uint64_t{randSeed()};
    }

private:
    // a patch's load: its layout, its cells' centres, the profiles there (n: the density with the
    //  background) and the streams' base seed
    struct PatchLoad
    {
        Layout const& layout;
        CoordinateVectors<dimension> cells;
        MaxwellianInitFunctions fns;
        std::vector<double> n;
        std::uint64_t seed;
    };

    PatchLoad patch_load_(Layout const& layout) const
    {
        auto cells
            = coordinate_vectors(layout.dx, layout.cells,
                                 mkn::kul::ConstArray<QtyCentering, dimension>(QtyCentering::dual));
        MaxwellianInitFunctions fns{density_,       bulkVelocity_, thermalVelocity_,
                                    magneticField_, basis_,        cells.spans()};
        auto const density = std::get<0>(fns());
        std::vector<double> n(density, density + cells.size());
        for (auto& v : n)
            v += densityBackground_;
        return {layout, std::move(cells), std::move(fns), std::move(n), baseSeed(rngSeed_)};
    }

    bool populated_(PatchLoad const& load, std::size_t const c) const
    {
        return load.n[c] >= densityCutOff_;
    }

    // cell c's particles to draw (c its index in load.cells)
    MaxwellianCell<dimension> cell_(PatchLoad const& load, std::size_t const c) const
    {
        auto const [density, V, Vth] = load.fns();
        auto const iCell             = load.cells.points[c].toArray();
        MaxwellianCell<dimension> cell{
            iCell,
            {load.n[c], {V[0][c], V[1][c], V[2][c]}, {Vth[0][c], Vth[1][c], Vth[2][c]}},
            nbrParticlePerCell_,
            damn::core::cell_key(load.seed, populationKey_, load.layout.level, iCell)};
        if (basis_ == Basis::Magnetic)
        {
            auto const B             = load.fns.B();
            cell.maxwellian.in_basis = true;
            localMagneticBasis({B[0][c], B[1][c], B[2][c]}, cell.maxwellian.basis);
        }
        return cell;
    }

    // room_, and on the host each SoAChunked cell's particles reserved in its chunk
    void reserve_(auto& out, PatchLoad const& load) const;

    // the populated cells' particles to draw
    std::vector<MaxwellianCell<dimension>> cells_(PatchLoad const& load) const
    {
        std::vector<MaxwellianCell<dimension>> cells;
        for (std::size_t c = 0; c < load.cells.size(); ++c)
            if (populated_(load, c))
                cells.emplace_back(cell_(load, c));
        return cells;
    }

    // capacity for the populated cells' particles, and for arrivals
    void room_(auto& out, PatchLoad const& load) const;

    // chunked tiles: each tile's own cells' particles reserved in its array once, then written in
    //  place (an append per particle would reserve a cell per particle, each a pass over the tile)
    void fill_tiles_(Particles& particles, PatchLoad const& load) const;

    InputFunction density_;
    std::array<InputFunction, 3> bulkVelocity_;
    std::array<InputFunction, 3> thermalVelocity_;
    std::array<InputFunction, 3> magneticField_;

    double densityCutOff_ = 1e-5;
    std::uint32_t nbrParticlePerCell_;
    Basis basis_;
    std::optional<std::size_t> rngSeed_;
    std::uint64_t populationKey_;
    double over_alloc_factor_ = default_over_alloc<Particles::layout_mode>;
    MaxwellianDraws draws_    = MaxwellianDraws::stream;
    // the constant part of the density, added to the density function (which then holds what
    //  varies, never taking the density below the cutoff where the background is above it): a
    //  background at least the cutoff populates every cell (declared last: initialized last)
    double densityBackground_ = 0.;
};


template<typename Particles_t, typename Layout>
std::size_t
MaxwellianParticleInitializer<Particles_t, Layout>::nbrParticles(Layout const& layout) const
{
    if (densityBackground_ >= densityCutOff_)
        return layout.cells.size() * nbrParticlePerCell_;

    auto const cells = coordinate_vectors(
        layout.dx, layout.cells, mkn::kul::ConstArray<QtyCentering, dimension>(QtyCentering::dual));
    auto const n = density_(cells.spans());

    std::size_t populated = 0;
    for (std::size_t i = 0; i < n->size(); ++i)
        populated += (n->data()[i] + densityBackground_ >= densityCutOff_);
    return populated * nbrParticlePerCell_;
}


template<typename Particles_t, typename Layout>
void MaxwellianParticleInitializer<Particles_t, Layout>::room_(auto& out,
                                                               PatchLoad const& load) const
{
    auto const& layout = load.layout;
    if constexpr (is_tiled(Particles_t::layout_mode)
                  and !requires { requires Particles_t::chunked; })
    { // per tile storage: reserve where the particles will land, with room for arrivals
        core::reserve(out, layout.cells, nbrParticlePerCell_, over_alloc_factor_);
    }
    else
    { // flat storage: cells above the density cutoff, plus room for incoming particles
        std::size_t expected_size = 0;
        for (std::size_t c = 0; c < load.cells.size(); ++c)
            expected_size += populated_(load, c) ? nbrParticlePerCell_ : 0;
        if constexpr (requires { out.reserve(expected_size); }) // not per cell (AoSPCTS)
            out.reserve(expected_size
                        + arrival_room(layout.cells, nbrParticlePerCell_, over_alloc_factor_));
    }
}


template<typename Particles_t, typename Layout>
void MaxwellianParticleInitializer<Particles_t, Layout>::reserve_(auto& out,
                                                                  PatchLoad const& load) const
{
    room_(out, load);
    if constexpr (std::decay_t<decltype(out)>::layout_mode == LayoutMode::SoAChunked)
    { // each cell's particles reserved first, then written in place
        for (std::size_t c = 0; c < load.cells.size(); ++c)
            if (populated_(load, c))
                out.expect_arrivals(load.cells.points[c].toArray(), nbrParticlePerCell_);
        out.reserve_arrivals();
    }
}


template<typename Particles_t, typename Layout>
void MaxwellianParticleInitializer<Particles_t, Layout>::fill_tiles_(Particles_t& particles,
                                                                     PatchLoad const& load) const
{
    auto const& layout = load.layout;
    for (auto& tile : particles())
        if (auto const own = layout.cells * tile)
        {
            auto& array    = tile();
            auto const idx = [&](auto const& p) { // its index in cells
                damn::core::Point<int, dimension> const cell{p};
                auto const i = Chunks<dimension>::flat(layout.cells, cell);
                assert(load.cells.points[i] == cell);
                return i;
            };
            damn::core::for_each_point(*own, [&](auto const& p) {
                if (auto const i = idx(p); populated_(load, i))
                    array.expect_arrivals(load.cells.points[i].toArray(), nbrParticlePerCell_);
            });
            array.reserve_arrivals();
            damn::core::for_each_point(*own, [&](auto const& p) {
                if (auto const i = idx(p); populated_(load, i))
                    load_maxwellian_cell(array, cell_(load, i), draws_);
            });
        }
}


// the patch's profiles, room for its particles, then each populated cell's particles
template<typename Particles_t, typename Layout>
void MaxwellianParticleInitializer<Particles_t, Layout>::loadParticles(Particles_t& particles,
                                                                       Layout const& layout) const
{
    DAMN_LOG_SCOPE(2, "MaxwellianParticleInitializer::loadParticles");
    auto const load = patch_load_(layout);

    if constexpr (is_tiled(Particles_t::layout_mode)
                  and requires { requires Particles_t::chunked; })
    {
        reserve_(particles, load);
        fill_tiles_(particles, load);
    }
    else
    {
        auto const cells = cells_(load);
        if constexpr (maxwellian_on_device<Particles_t>)
            room_(particles, load); // the chunks' room laid out on the device
        else
            reserve_(particles, load);
        load_maxwellian_cells(particles, std::span<MaxwellianCell<dimension> const>{cells}, draws_);
    }
    particles.template on_appended<ParticleType::Domain>();
}

} // namespace plamn::core


#endif
