#ifndef PLAMN_CORE_DATA_CLUSTERS_HPP
#define PLAMN_CORE_DATA_CLUSTERS_HPP

// how a level's patches are grouped into clusters, worked on together (a copy's receiving tile
//  sets today): doc/simulator/clusters.md

#include "damn/core/one_of.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace damn::core
{
template<typename Type, std::size_t dim>
struct Box;
} // namespace damn::core
namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

namespace plamn::core
{
enum class ClustersMode : std::uint8_t { patch, all, blocks, coupling };
} // namespace plamn::core

template<>
struct mkn::kul::dao::names<plamn::core::ClustersMode>
{
    static constexpr std::string_view of[] = {"patch", "all", "blocks", "coupling"};
};

namespace plamn::core
{
// each patch its own cluster
struct ClustersPatch
{
    void validate() const {}
};

// every patch in one cluster
struct ClustersAll
{
    void validate() const {}
};

// blocks of side^dim patches: a patch's lower corner over side of its extents
struct ClustersBlocks
{
    std::size_t side = 2;

    void validate() const
    {
        if (side < 1)
            throw std::runtime_error("ClustersBlocks: side above 0");
    }
};

// two clusters: the patches the finer level reads (its boxes coarsened, grown by the coupling
//  band and margin more cells), then the rest, decoupled from it for the coarser step
//  (Simulator::clusters); their storage one, the level's: the split moves with the finer level.
//  margin: how far the rest's lag may spoil the first cluster's values, kept from what the finer
//  level reads; < 0: a phase of the step's stages (Simulator::coupling_margin_).
//  lag: the stages the rest holds back until the finer level has stepped (work_mode/clusters),
//  the first's alone meanwhile, its copies between its patches only (solver advance_lagged); 0:
//  in step
struct ClustersCoupling
{
    int margin      = -1;
    std::size_t lag = 0;
    // every retune coarse steps: one in lockstep, one lagged, both timed; the faster for the
    //  rest (0: always lagged)
    std::size_t retune = 0;

    void validate() const
    {
        if (retune == 1)
            throw std::runtime_error("ClustersCoupling: retune 0 (off) or 2 and above");
        if (margin < -1)
            throw std::runtime_error("ClustersCoupling: margin -1 (a phase's) or above");
        if (lag > 9)
            throw std::runtime_error("ClustersCoupling: lag 0 to 9 stages");
    }
};

// a spec per clusters mode (damn's one_of.hpp), in ClustersMode's order
using ClustersSpec
    = damn::core::OneOf<ClustersMode, ClustersPatch, ClustersAll, ClustersBlocks, ClustersCoupling>;

// the cluster of patch i, its box box: equal keys, one cluster
template<std::size_t dim>
using ClusterKey = std::array<long, dim + 1>;

template<std::size_t dim>
ClusterKey<dim> cluster_key(ClustersPatch const&, damn::core::Box<int, dim> const&,
                            std::size_t const i)
{
    ClusterKey<dim> key{};
    key[dim] = static_cast<long>(i);
    return key;
}

template<std::size_t dim>
ClusterKey<dim> cluster_key(ClustersAll const&, damn::core::Box<int, dim> const&, std::size_t)
{
    return {};
}

template<std::size_t dim>
ClusterKey<dim> cluster_key(ClustersBlocks const& blocks, damn::core::Box<int, dim> const& box,
                            std::size_t)
{
    ClusterKey<dim> key{};
    for (std::size_t d = 0; d < dim; ++d)
    {
        long const side = static_cast<long>(blocks.side) * (box.upper[d] - box.lower[d] + 1);
        long const at   = box.lower[d];
        key[d]          = at >= 0 ? at / side : -((side - 1 - at) / side); // floor
    }
    return key;
}

// coupling: by the finer level, not a patch's box (Simulator::clusters); here one, as all
template<std::size_t dim>
ClusterKey<dim> cluster_key(ClustersCoupling const&, damn::core::Box<int, dim> const&, std::size_t)
{
    return {};
}

// spec null: each patch its own (ClustersPatch)
template<std::size_t dim>
ClusterKey<dim> cluster_key(ClustersSpec const* const spec, damn::core::Box<int, dim> const& box,
                            std::size_t const i)
{
    if (!spec)
        return cluster_key(ClustersPatch{}, box, i);
    return (*spec)([&](auto const& dao) { return cluster_key(dao, box, i); });
}

// the sets object a patch's data is in: its cluster's (all, blocks); patch mode, or none, one for
//  the level (sets a patch would multiply allocations and launches); coupling: the level's
template<std::size_t dim>
ClusterKey<dim> storage_key(ClustersSpec const* const spec, damn::core::Box<int, dim> const& box)
{
    if (!spec or spec->mode == ClustersMode::patch or spec->mode == ClustersMode::coupling)
        return {};
    return cluster_key(spec, box, 0);
}

} // namespace plamn::core

#endif /*PLAMN_CORE_DATA_CLUSTERS_HPP*/
