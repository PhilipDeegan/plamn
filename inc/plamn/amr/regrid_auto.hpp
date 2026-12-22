#ifndef PLAMN_AMR_REGRID_AUTO_HPP
#define PLAMN_AMR_REGRID_AUTO_HPP

// regrid mode auto (doc/simulator/simulator.md): at a regrid offer, a regrid only where the tags
//  ask for another hierarchy, PHARE's rules 1 to 4 (its regrid="auto", without the cost rule)

#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"

#include <cstddef>
#include <format>
#include <optional>
#include <vector>

namespace plamn::amr
{

// where a level's tags sit (this rank's): any at all (none near its edge), any outside the finer
//  level, any near its own edge
struct LevelProbe
{
    bool tagged = false, outside_finer = false, near_edge = false;
};

// what a level's tags are told apart by, in its own cells: its boxes (every rank's), its domain,
//  its finer level's boxes coarsened (none: no finer level) and their periodic images (shifts,
//  the null shift included), the nesting buffer (0: level 0, no coarser level)
template<std::size_t dim>
struct ProbeRegions
{
    using Box_t   = damn::core::Box<int, dim>;
    using Point_t = damn::core::Point<int, dim>;

    std::vector<Box_t> level{};
    Box_t domain{};
    std::optional<std::vector<Box_t>> finer{};
    std::vector<Point_t> shifts{};
    int nesting_buffer = 0;
};

// a level's tags probed: a tag within the nesting buffer of the level's edge (cells of the domain
//  outside the level) is near its edge and counted apart; any other is tagged, and outside the
//  finer level unless one of its boxes (or periodic images) holds it
template<std::size_t dim>
LevelProbe probe(std::vector<damn::core::Point<int, dim>> const& tags,
                 ProbeRegions<dim> const& regions);

// the coarsest level from offered whose finer levels must be rebuilt (the root of the regrid),
//  none: the hierarchy kept. probes: every rank's, per level from offered to last (the last
//  level that can have a finer one), finest: the finest level there is. A level needs it when
//  it is the finest and tagged (a new level), else when a tag is outside the finer level (edge),
//  the finer level has a tag near its edge (ratchet: level j + 2 cannot follow it) or nothing
//  is tagged (the finer levels go)
std::optional<int> first_to_rebuild(std::vector<LevelProbe> const& probes, int offered, int finest);

} // namespace plamn::amr


namespace plamn::amr
{

template<std::size_t dim>
LevelProbe probe(std::vector<damn::core::Point<int, dim>> const& tags,
                 ProbeRegions<dim> const& regions)
{
    using Box_t = damn::core::Box<int, dim>;
    LevelProbe out;
    auto const near_edge = [&](auto const& tag) {
        if (regions.nesting_buffer == 0)
            return false;
        bool near = false;
        auto const around
            = damn::core::grow(Box_t{tag, tag}, regions.nesting_buffer) * regions.domain;
        if (around)
            damn::core::for_each_point(*around, [&](auto const& p) {
                near = near or !damn::core::isIn(p, regions.level);
            });
        return near;
    };
    auto const in_finer = [&](auto const& tag) {
        for (auto const& b : *regions.finer)
            for (auto const& s : regions.shifts)
                if (damn::core::isIn(tag, damn::core::shift(b, s)))
                    return true;
        return false;
    };
    for (auto const& tag : tags)
    {
        if (near_edge(tag))
        {
            out.near_edge = true;
            continue;
        }
        out.tagged = true;
        if (regions.finer and !in_finer(tag))
            out.outside_finer = true;
        if (out.outside_finer and (out.near_edge or regions.nesting_buffer == 0))
            break; // nothing more to learn
    }
    return out;
}

inline std::optional<int> first_to_rebuild(std::vector<LevelProbe> const& probes, int const offered,
                                           int const finest)
{
    auto const last = offered + static_cast<int>(probes.size()) - 1;
    for (int j = offered; j <= last; ++j)
    {
        auto const& p = probes[static_cast<std::size_t>(j - offered)];
        if (j == finest ? p.tagged
                        : p.outside_finer or !p.tagged
                              or (j + 1 <= last
                                  and probes[static_cast<std::size_t>(j + 1 - offered)].near_edge))
            return j;
    }
    return std::nullopt;
}

} // namespace plamn::amr

#endif // PLAMN_AMR_REGRID_AUTO_HPP
