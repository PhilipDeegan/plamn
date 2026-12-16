#ifndef PLAMN_HIERARCHY_REGRID_HPP
#define PLAMN_HIERARCHY_REGRID_HPP

// a hierarchy's level made anew: its data moved to its new boxes (regrid), its links built
//  (link). What its new patches hold besides is the model's

// IWYU pragma: no_forward_declare plamn::hierarchy::Hierarchy

#include "plamn/amr/leases.hpp"
#include "plamn/amr/untiled.hpp"

#include "plamn/hierarchy/hierarchy.hpp"

#include "damn/amr/hierarchy.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/neighbours.hpp"
#include "damn/amr/regrid.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/mpi/regrid.hpp"

#include "mkn/kul/std/array.hpp"

#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::hierarchy
{
// a regrid's new patches made (make) in the level's sets (sets), or apart when they did not fit
//  there: regrid frees the dropped patches' slots in sets
template<typename Make, typename Sets>
struct RegridMake
{
    Make make;
    std::shared_ptr<Sets> sets;
    auto operator()(auto const& p) const { return make(p); }
};

// damn's regrid of ld by map, MPI when there are ranks (mpi: forced): tiled fields moved on
//  untiled temporaries, the old patches' read, each new one's leased as made and written back
//  after
template<std::size_t dim>
auto regrid(Hierarchy<dim> const& h, auto const& map, auto&& ld, auto const& make);
auto regrid(auto const& map, auto&& ld, auto const& make, bool mpi);

// level ln's links: its neighbours reaching reach cells, its map to the coarser level
//  coarser_reach, the level ghost cells of each local patch of models' level ln (gw: its field
//  ghosts); a new generation
template<std::size_t dim>
void link(Hierarchy<dim>& h, auto& models, int ln, int reach, int coarser_reach, int gw);

} // namespace plamn::hierarchy

namespace plamn::hierarchy::detail
{
// the new patches' places in their level's sets settled (RegridMake's)
void settle(auto& ld, auto const& make);
template<typename Make, typename Sets>
void settle(auto& ld, RegridMake<Make, Sets> const& make);
} // namespace plamn::hierarchy::detail

namespace plamn::hierarchy
{



template<std::size_t dim>
auto regrid(Hierarchy<dim> const& h, auto const& map, auto&& ld, auto const& make)
{
    return regrid(map, std::move(ld), make, h.mpi());
}

auto regrid(auto const& map, auto&& ld, auto const& make, bool const mpi)
{
    for (auto& patch : ld.data)
        amr::lease_all(*patch, amr::Lease::read);
    auto const made = [&](auto const& p) {
        auto patch = make(p);
        amr::lease_all(*patch, amr::Lease::fill);
        return patch;
    };
    auto out = mpi ? damn::mpi::regrid(map, std::move(ld), made)
                   : damn::amr::regrid(map, std::move(ld), made);
    amr::release(out);
    detail::settle(out, make);
    return out;
}

template<std::size_t dim>
void link(Hierarchy<dim>& h, auto& models, int const ln, int const reach, int const coarser_reach,
          int const gw)
{
    auto& l = h.levels[ln];
    ++l.generation; // a new decomposition: what is kept per decomposition is stale
    l.neighbours = damn::amr::make_neighbours(h.boxes, ln, h.rank, h.topology, reach);
    if (ln == 0)
        return;
    l.to_coarser = damn::amr::make_level_map(h.boxes, ln - 1, h.rank, h.topology, coarser_reach);
    l.level_ghost_cells.clear();
    models.visit(static_cast<std::size_t>(ln), [&](auto& model) {
        for (auto const& p : model.levels[ln].patches)
        {
            auto& cells = l.level_ghost_cells.emplace_back();
            cells.push_back(damn::core::grow(p.box, mkn::kul::ConstArray<int, dim>(gw)));
            for (auto const& covered : damn::amr::covered_by_level(h.boxes, ln, cells.front()))
            {
                std::vector<damn::core::Box<int, dim>> rest;
                for (auto const& c : cells)
                    for (auto const& r : c.remove(covered))
                        rest.push_back(r);
                cells = std::move(rest);
            }
        }
    });
}

} // namespace plamn::hierarchy

namespace plamn::hierarchy::detail
{
void settle(auto&, auto const&) {}

template<typename Make, typename Sets>
void settle(auto& ld, RegridMake<Make, Sets> const& make)
{
    using Patch_t = std::remove_cvref_t<decltype(*ld.data[0])>;
    Patch_t::Storage::settle(ld.data, make.sets);
}

} // namespace plamn::hierarchy::detail

#endif // PLAMN_HIERARCHY_REGRID_HPP
