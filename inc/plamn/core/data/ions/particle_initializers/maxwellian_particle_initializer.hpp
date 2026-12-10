#ifndef PLAMN_FLUID_PARTICLE_INITIALIZER_HPP
#define PLAMN_FLUID_PARTICLE_INITIALIZER_HPP

#include "plamn/initializer/data_provider.hpp"

#include "plamn/core/data/grid/coordinates.hpp"
#include "plamn/core/data/ions/particle_initializers/maxwellian_def.hpp"
#include "plamn/core/data/ions/particle_initializers/particle_initializer.hpp"
#include "plamn/core/data/particles/appending/particles_appending.hpp"
#include "plamn/core/data/particles/mutators/chunked.hpp"
#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particles.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/models/quantities/quantity.hpp"

#include "damn/core/def.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/math/random.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/span.hpp"

#include "mkn/kul/for.hpp"
#include "mkn/kul/random.hpp"
#include "mkn/kul/span.hpp"
#include "mkn/kul/std/array.hpp"
#include "phlop/timing/scope.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core
{
enum class Basis { Magnetic, Cartesian };


void maxwellianVelocity(std::array<double, 3> const& V, std::array<double, 3> const& Vth,
                        auto& generator, std::array<double, 3>& partVelocity)
{
    std::normal_distribution<> maxwellX(V[0], Vth[0]);
    std::normal_distribution<> maxwellY(V[1], Vth[1]);
    std::normal_distribution<> maxwellZ(V[2], Vth[2]);

    partVelocity[0] = maxwellX(generator);
    partVelocity[1] = maxwellY(generator);
    partVelocity[2] = maxwellZ(generator);
}


/** @brief a MaxwellianParticleInitializer is a ParticleInitializer that loads particles from a
 * local Maxwellian distribution given density, bulk velocity and thermal velocity profiles.
 *
 * Each cell draws its particles from its own generator, keyed by (seed, population name, level,
 * global AMR cell index), so a seeded load does not depend on the patch tiling, the number of
 * MPI ranks or the load balancing. Without a seed, the key base is drawn from std::random_device.
 * Seeded values are reproducible for a given standard library only, since the std distributions
 * used to draw positions and velocities are implementation-defined.
 */
// one cell's particles: nppc of weight n / nppc, Maxwellian velocities (V, Vth; in basis's
//  frame if given) and uniform positions in the cell, drawn from a stream keyed by key (a cell's
//  damn::core::cell_key: the same particles whichever patch or rank loads the cell)
void load_maxwellian_cell(auto& out, auto const& iCell, double const n,
                          std::array<double, 3> const& V, std::array<double, 3> const& Vth,
                          std::uint32_t const nppc, std::uint64_t const key,
                          std::array<std::array<double, 3>, 3> const* const basis = nullptr)
{
    auto constexpr dim = std::tuple_size_v<std::decay_t<decltype(iCell)>>;
    mkn::kul::SplitMix64 randGen{key};
    ParticleDeltaDistribution<double> deltaDistrib;
    std::array<double, 3> particleVelocity;
    for (std::uint32_t ipart = 0; ipart < nppc; ++ipart)
    {
        maxwellianVelocity(V, Vth, randGen, particleVelocity);
        if (basis)
            particleVelocity = basisTransform(*basis, particleVelocity);
        auto const delta
            = mkn::kul::for_N_make_array<dim>([&](auto) { return deltaDistrib(randGen); });
        out.emplace_back(n / nppc, iCell, delta, particleVelocity);
    }
}

template<typename Particles, typename Layout>
class MaxwellianParticleInitializer : public ParticleInitializer<Particles, Layout>
{
public:
    static constexpr auto dimension = Layout::dimension;
    using InputFunction             = plamn::initializer::InitFunction;

    MaxwellianParticleInitializer(
        InputFunction density, std::array<InputFunction, 3> const& bulkVelocity,
        std::array<InputFunction, 3> const& thermalVelocity,
        std::uint32_t const& nbrParticlesPerCell, std::optional<std::size_t> seed = {},
        Basis const basis                                 = Basis::Cartesian,
        std::array<InputFunction, 3> const& magneticField = {nullptr, nullptr, nullptr},
        double const densityCutOff = 1e-5, std::string const& populationName = "",
        double const over_alloc_factor = over_alloc_fraction<Particles::layout_mode>(),
        double const densityBackground = 0.)
        : density_{density}
        , bulkVelocity_{bulkVelocity}
        , thermalVelocity_{thermalVelocity}
        , magneticField_{magneticField}
        , densityCutOff_{densityCutOff}
        , nbrParticlePerCell_{nbrParticlesPerCell}
        , basis_{basis}
        , rngSeed_{seed}
        , populationKey_{mkn::kul::fnv1a64(populationName)}
        , over_alloc_factor_{over_alloc_factor}
        , densityBackground_{densityBackground}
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
    // the constant part of the density, added to the density function (which then holds what
    //  varies, never taking the density below the cutoff where the background is above it): a
    //  background at least the cutoff populates every cell (declared last: initialized last)
    double densityBackground_ = 0.;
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
void MaxwellianParticleInitializer<Particles_t, Layout>::loadParticles(Particles_t& particles,
                                                                       Layout const& layout) const
{
    DAMN_LOG_SCOPE(2, "MaxwellianParticleInitializer::loadParticles");
    auto const cells = coordinate_vectors(
        layout.dx, layout.cells, mkn::kul::ConstArray<QtyCentering, dimension>(QtyCentering::dual));

    auto const fns = MaxwellianInitFunctions{density_,       bulkVelocity_, thermalVelocity_,
                                             magneticField_, basis_,        cells.spans()};

    auto const [density, V, Vth] = fns();
    auto const seed              = baseSeed(rngSeed_);

    // the density: the function's values plus the background
    std::vector<double> with_background;
    double const* n = density;
    if (densityBackground_ != 0.)
    {
        with_background.assign(density, density + cells.size());
        for (auto& v : with_background)
            v += densityBackground_;
        n = with_background.data();
    }

    // GPU_UNIFIED SoAChunked: filled on the host in a CPU array, then one bulk copy per
    //  column (append_columns), instead of a host write into managed memory per particle
    bool constexpr static staged = Particles_t::layout_mode == LayoutMode::SoAChunked
                                   and Particles_t::alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
    using Staging_t              = std::conditional_t<
        staged, Particles<Particles_t::options.with_alloc(damn::AllocatorMode::CPU)>, Particles_t>;
    auto staging = [&]() {
        if constexpr (staged)
            return Staging_t{particles.box()};
        else
            return std::ref(particles);
    }();
    Staging_t& out = staging;

    // tiles of chunked arrays: a tile at a time, below
    bool constexpr static chunked_tiles
        = is_tiled(Particles_t::layout_mode) and requires { requires Particles_t::chunked; };
    if constexpr (is_tiled(Particles_t::layout_mode) and !chunked_tiles)
    { // per tile storage: reserve where the particles will land, with room for arrivals
        core::reserve(particles, layout.cells, nbrParticlePerCell_, over_alloc_factor_);
    }
    else
    { // flat storage: cells above the density cutoff, plus room for incoming particles
        auto const expected_size = std::accumulate(
            n, n + cells.size(), std::size_t{0}, [&](auto const& sum, auto const& density_value) {
                return (density_value >= densityCutOff_) ? sum + nbrParticlePerCell_ : sum;
            });

        if constexpr (requires { out.reserve(expected_size); }) // not per cell (AoSPCTS)
            out.reserve(expected_size
                        + arrival_room(layout.cells, nbrParticlePerCell_, over_alloc_factor_));
    }

    if constexpr (Staging_t::layout_mode == LayoutMode::SoAChunked)
    { // each cell's particles reserved first, then written in place
        for (std::size_t c = 0; c < cells.size(); ++c)
            if (n[c] >= densityCutOff_)
                out.expect_arrivals(cells.points[c].toArray(), nbrParticlePerCell_);
        out.reserve_arrivals();
    }

    // cell c's particles (its index in cells) into to
    auto const load_cell = [&](auto& to, std::size_t const flatCellIdx) {
        std::array<std::array<double, 3>, 3> basis{}; // set and read only for Basis::Magnetic
        if (basis_ == Basis::Magnetic)
        {
            auto const B = fns.B();
            localMagneticBasis({B[0][flatCellIdx], B[1][flatCellIdx], B[2][flatCellIdx]}, basis);
        }
        load_maxwellian_cell(to, cells.points[flatCellIdx].toArray(), n[flatCellIdx],
                             {V[0][flatCellIdx], V[1][flatCellIdx], V[2][flatCellIdx]},
                             {Vth[0][flatCellIdx], Vth[1][flatCellIdx], Vth[2][flatCellIdx]},
                             nbrParticlePerCell_,
                             damn::core::cell_key(seed, populationKey_, layout.level,
                                                  cells.points[flatCellIdx].toArray()),
                             basis_ == Basis::Magnetic ? &basis : nullptr);
    };

    if constexpr (chunked_tiles)
    { // each tile's own cells: their particles reserved in its array once, then written in place
        //  (an append per particle would reserve a cell per particle, each a pass over the tile)
        for (auto& tile : particles())
            if (auto const own = layout.cells * tile)
            {
                auto& array    = tile();
                auto const idx = [&](auto const& p) { // its index in cells
                    damn::core::Point<int, dimension> const cell{p};
                    auto const i = Chunks<dimension>::flat(layout.cells, cell);
                    assert(cells.points[i] == cell);
                    return i;
                };
                damn::core::for_each_point(*own, [&](auto const& p) {
                    if (auto const i = idx(p); n[i] >= densityCutOff_)
                        array.expect_arrivals(cells.points[i].toArray(), nbrParticlePerCell_);
                });
                array.reserve_arrivals();
                damn::core::for_each_point(*own, [&](auto const& p) {
                    if (auto const i = idx(p); n[i] >= densityCutOff_)
                        load_cell(array, i);
                });
            }
    }
    else
        for (std::size_t flatCellIdx = 0; flatCellIdx < cells.size(); ++flatCellIdx)
            if (n[flatCellIdx] >= densityCutOff_)
                load_cell(out, flatCellIdx);

    if constexpr (staged)
        particles.append_columns(out);
    particles.template on_appended<ParticleType::Domain>();
}

} // namespace plamn::core


#endif
