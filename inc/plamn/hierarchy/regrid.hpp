#ifndef PLAMN_HIERARCHY_REGRID_HPP
#define PLAMN_HIERARCHY_REGRID_HPP

// a hierarchy's level made anew: its data moved to its new boxes (regrid), its links built
//  (link). What its new patches hold besides is the model's

// IWYU pragma: no_forward_declare plamn::hierarchy::Hierarchy

#include "plamn/hierarchy/hierarchy.hpp"

#include "damn/amr/cartesian/links.hpp"
#include "damn/amr/leases.hpp"
#include "damn/amr/regrid.hpp"
#include "damn/amr/untiled.hpp"
#include "damn/mpi/regrid.hpp"

#include <cstddef>
#include <format>
#include <initializer_list>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace plamn::hierarchy
{
// one of a level's sets (a cluster's) at a regrid: its new patches made there, or in apart when
//  they did not fit
template<typename Sets>
struct RegridSettle
{
    std::shared_ptr<Sets> sets, apart;
};

// a regrid's new patches made (make) in their cluster's sets, or apart: regrid frees the dropped
//  patches' slots in each sets and takes its apart in
template<typename Make, typename Sets>
struct RegridMake
{
    Make make;
    std::vector<RegridSettle<Sets>> settles;
    auto operator()(auto const& p) const { return make(p); }
};

// damn's regrid of ld by map, MPI when there are ranks (mpi: forced): tiled fields moved on
//  untiled temporaries, the old patches' read, each new one's leased as made and written back
//  after
template<std::size_t dim>
auto regrid(Hierarchy<dim> const& h, auto const& map, auto&& ld, auto const& make);
auto regrid(auto const& map, auto&& ld, auto const& make, bool mpi);

// level ln's links (damn::amr::cartesian::link) for models' level ln's patches, reach the model's;
//  a new generation
template<std::size_t dim>
void link(Hierarchy<dim>& h, auto& models, int ln, damn::amr::cartesian::Reach const& reach);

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
        damn::amr::lease_all(*patch, damn::amr::Lease::read);
    auto const made = [&](auto const& p) {
        auto patch = make(p);
        damn::amr::lease_all(*patch, damn::amr::Lease::fill);
        return patch;
    };
    auto out = mpi ? damn::mpi::regrid(map, std::move(ld), made)
                   : damn::amr::regrid(map, std::move(ld), made);
    damn::amr::release(out);
    detail::settle(out, make);
    return out;
}

template<std::size_t dim>
void link(Hierarchy<dim>& h, auto& models, int const ln, damn::amr::cartesian::Reach const& reach)
{
    auto& l      = h.levels[ln];
    l.generation = ++h.generations; // a new decomposition: what is kept per decomposition is stale
    models.visit(static_cast<std::size_t>(ln), [&](auto& model) {
        l.links = damn::amr::cartesian::link(h.boxes, static_cast<std::size_t>(ln),
                                             model.levels[ln].patches, h.rank, h.topology, reach);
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
    // the patches by their sets, once: each settle sees its sets' and apart's alone
    std::unordered_map<void const*, std::vector<Patch_t*>> of;
    for (auto& patch : ld.data)
        of[patch->binding_.sets.get()].push_back(patch.get());
    std::vector<Patch_t*> group;
    for (auto const& s : make.settles)
    {
        group.clear();
        for (void const* const key :
             {static_cast<void const*>(s.sets.get()), static_cast<void const*>(s.apart.get())})
            if (auto const it = of.find(key); key and it != of.end())
                group.insert(group.end(), it->second.begin(), it->second.end());
        Patch_t::Storage::settle(group, s.sets, s.apart);
    }
}

} // namespace plamn::hierarchy::detail

#endif // PLAMN_HIERARCHY_REGRID_HPP
