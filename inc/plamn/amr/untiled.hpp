#ifndef PLAMN_AMR_UNTILED_HPP
#define PLAMN_AMR_UNTILED_HPP

// untiled temporaries of a patch's tiled fields, for what works on whole patches (damn's
//  schedules): doc/amr/untiled.md
// a lease sets every value of its temporary, nothing carries over from an earlier use (no NaN
//  into a sum)

#include "damn/core/def.hpp"
#include "plamn/amr/resources.hpp"
#include "plamn/core/data/field/box_copies.hpp"
#include "plamn/core/data/field/field_tiles.hpp"
#include "plamn/core/data/grid/patch_layout.hpp"
#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <format>
#include <vector>

namespace plamn::amr
{
enum class Lease : std::uint8_t { read, fill, sum };

template<typename Tiled>
class Untiled
{
public:
    using grid_type  = Tiled::grid_type;      // owns a temporary's memory: the pool only
    using field_type = grid_type::field_type; // a view of it: what leases hand out
    using pq_type    = Tiled::physical_quantity_type;

    // the box copies a level's leases and releases are collected in, run once per level
    static auto& copies() { return core::box_copies<Tiled::alloc_mode, Tiled::dimension>(); }

    field_type& lease(std::string const& name, Tiled& tiled, auto const& layout, Lease const how)
    {
        auto& leased = lease(name, tiled, layout, how, copies());
        copies().run();
        return leased;
    }

    // the temporary's values once copies run
    field_type& lease(std::string const& name, Tiled& tiled, auto const& layout, Lease const how,
                      auto& copies)
    {
        if (auto* const leased = find(name))
            return *leased; // leased once for this operation (a name both src and dst)

        auto const pq = tiled.physicalQuantity();
        auto& pool    = pools_[pq];
        auto& used    = used_[pq];
        if (used == pool.size())
            pool.push_back(std::make_unique<grid_type>(name, layout, pq));
        auto& tmp = **pool[used++]; // the grid's view, no reallocation

        if (how == Lease::sum)
            core::summed_into(copies, tmp, tiled);
        else
            core::owned_into(copies, tmp, tiled);
        if (n_active_ == active_.size())
            active_.emplace_back();
        auto& a      = active_[n_active_++];
        a.name       = name; // the kept string's storage
        a.tiled      = std::addressof(tiled);
        a.tmp        = std::addressof(tmp);
        a.write_back = how != Lease::read;
        return tmp;
    }

    field_type* find(std::string const& name) const
    {
        for (std::size_t i = 0; i < n_active_; ++i)
            if (active_[i].name == name)
                return active_[i].tmp;
        return nullptr;
    }

    MKN_KUL_FN_SIG_RET bool leased() const { return n_active_ > 0; }

    void release()
    {
        release(copies());
        copies().run();
    }

    // the temporaries are reused by the next lease: run copies before it
    void release(auto& copies)
    {
        for (std::size_t i = 0; i < n_active_; ++i)
            if (auto const& a = active_[i]; a.write_back)
                core::into_tile_ghosts(copies, *a.tiled, *a.tmp);
        n_active_ = 0;
        for (auto& entry : used_) // the entries kept: leased again every step
            entry.second = 0;
    }

private:
    struct Active
    {
        std::string name;
        Tiled* tiled    = nullptr;
        field_type* tmp = nullptr;
        bool write_back = false;
    };

    std::map<pq_type, std::vector<std::unique_ptr<grid_type>>> pools_;
    std::map<pq_type, std::size_t> used_;
    std::vector<Active> active_; // [0, n_active_): this operation's, the rest kept for reuse
    std::size_t n_active_ = 0;
};

// a patch's untiled temporaries when its grids are tiled, else a placeholder that holds none
template<typename Grid_t>
struct NotTiled
{
    using field_type = Grid_t;
    Grid_t* find(std::string const&) const { return nullptr; }
    bool leased() const { return false; }
    void release() {}
};
template<typename Grid_t>
using UntiledFor_t
    = std::conditional_t<core::is_field_tile_set_v<Grid_t>, Untiled<Grid_t>, NotTiled<Grid_t>>;

// the untiled grid of Grid_t's values: a tile set's, else Grid_t itself
template<typename Grid_t>
struct untiled_grid
{
    using type = Grid_t;
};
template<typename Grid_t>
    requires core::is_field_tile_set_v<Grid_t>
struct untiled_grid<Grid_t>
{
    using type = Grid_t::grid_type;
};
template<typename Grid_t>
using untiled_grid_t = untiled_grid<Grid_t>::type;

// a patch's untiled temporaries of no field of its own (e.g. a coarser MHD level's primitives
//  refined over a hybrid level), named while leased: damn's schedules find them by name, the
//  patch's resources list them only then (never moved by a regrid). A lease's values are left
//  as they were (NaN in debug builds): what reads them writes them first. Its own release: the
//  tiled fields' leases (Untiled) come and go meanwhile
template<typename Grid>
class Temporaries
{
public:
    using field_type = Grid::field_type;
    using pq_type    = Grid::physical_quantity_type;

    field_type& lease(std::string const& name, pq_type const pq, auto const& layout)
    {
        if (auto* const leased = find(name))
            return *leased;
        auto& pool = pools_[pq];
        auto& used = used_[pq];
        if (used == pool.size())
            pool.push_back(std::make_unique<Grid>(name, layout, pq));
        auto& tmp = **pool[used++]; // the grid's view, no reallocation
        if constexpr (DAMN_DEBUG)
            pool[used - 1]->fill(std::numeric_limits<double>::quiet_NaN());
        if (n_active_ == active_.size())
            active_.emplace_back();
        active_[n_active_++] = {name, std::addressof(tmp)};
        return tmp;
    }

    field_type* find(std::string const& name) const
    {
        for (std::size_t i = 0; i < n_active_; ++i)
            if (active_[i].name == name)
                return active_[i].tmp;
        return nullptr;
    }

    // fn(name, field) for each leased temporary
    void for_each(auto&& fn)
    {
        for (std::size_t i = 0; i < n_active_; ++i)
            fn(active_[i].name, *active_[i].tmp);
    }

    void release()
    {
        n_active_ = 0;
        for (auto& entry : used_) // the grids kept: leased again
            entry.second = 0;
    }

private:
    struct Active
    {
        std::string name;
        field_type* tmp = nullptr;
    };

    std::map<pq_type, std::vector<std::unique_ptr<Grid>>> pools_;
    std::map<pq_type, std::size_t> used_;
    std::vector<Active> active_; // [0, n_active_): leased, the rest kept for reuse
    std::size_t n_active_ = 0;
};

// fn(an untiled field of field's values): the field itself when it is not tiled, else a
//  temporary of its tiles' values, for an occasional whole patch read (diagnostics)
template<core::TiledField Field>
void with_untiled(Field const& field, auto&& fn)
{
    using Grid_t      = typename Field::grid_type;
    auto const layout = core::sub_layout(field()[0].layout(), field.box());
    Grid_t tmp{field.name(), layout, field.physicalQuantity()};
    auto& copies = Untiled<Field>::copies();
    core::owned_into(copies, *tmp, field);
    copies.run();
    fn(std::as_const(*tmp));
}
void with_untiled(auto const& field, auto&& fn)
    requires(!core::TiledField<decltype(field)>)
{
    fn(field);
}

// fn(an untiled field of field's values) then those values back into field: a tiled field's
//  every tile ghost box (outer and inner ghosts), an untiled field is passed itself
template<core::TiledField Field>
void modify_untiled(Field& field, auto&& fn)
{
    using Grid_t      = typename Field::grid_type;
    auto const layout = core::sub_layout(field()[0].layout(), field.box());
    Grid_t tmp{field.name(), layout, field.physicalQuantity()};
    auto& copies = Untiled<Field>::copies();
    core::owned_into(copies, *tmp, field);
    copies.run();
    fn(*tmp);
    core::into_tile_ghosts(copies, field, *tmp);
    copies.run();
}
void modify_untiled(auto& field, auto&& fn)
    requires(!core::TiledField<decltype(field)>)
{
    fn(field);
}

// fn(name, the field resource damn sees for a patch's grid): a tiled grid's leased untiled
//  temporary (none outside a lease), an untiled grid itself
template<std::uint32_t gw>
void field_resource_for(auto const& untiled, std::string const& name, core::TiledField auto&,
                        auto&& fn)
{
    using Field_t = typename std::decay_t<decltype(untiled)>::field_type;
    auto r        = FieldResource<Field_t, gw>{untiled.find(name)};
    fn(name, r);
}
template<std::uint32_t gw>
void field_resource_for(auto const&, std::string const& name, auto& grid, auto&& fn)
    requires(!core::TiledField<decltype(grid)>)
{
    auto r = field_resource<gw>(grid);
    fn(name, r);
}

// fn(std::array{&rx, &ry, &rz}): field resources over a vector's three component grids, untiled
//  (tiled ones: copies of their tiles, written back into every tile ghost box after fn)
template<std::uint32_t gw>
void with_untiled_resources(auto& grids, auto&& fn)
{
    modify_untiled(grids[0], [&](auto& x) {
        modify_untiled(grids[1], [&](auto& y) {
            modify_untiled(grids[2], [&](auto& z) {
                auto rx = field_resource<gw>(x);
                auto ry = field_resource<gw>(y);
                auto rz = field_resource<gw>(z);
                fn(std::array{&rx, &ry, &rz});
            });
        });
    });
}

} // namespace plamn::amr

#endif // PLAMN_AMR_UNTILED_HPP
