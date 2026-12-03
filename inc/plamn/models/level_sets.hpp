#ifndef PLAMN_MODELS_LEVEL_SETS_HPP
#define PLAMN_MODELS_LEVEL_SETS_HPP

// a model's sets on a level: an arena per set, every field's region laid out alike, a patch's
//  (and each of its tiles') start the same in every field of a centering, whatever its set or
//  quantity; a model with particles: the level's particle arrays, slot for slot:
//  doc/models/level_sets.md

#include "plamn/core/data/grid/patch_layout.hpp"
#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn/core/data/particles/particles_layout.hpp"
#include "plamn/models/level_arena.hpp"
#include "plamn/models/level_tile_set.hpp"
#include "plamn/models/set_spec.hpp"
#include "damn/core/geometry/box.hpp"
#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#include <tuple>

namespace plamn::models
{
// opts: the simulation's (its dimension, allocator, whether fields are tiled); Particles: the
//  model's particle arrays' type, void without particles
template<auto opts, typename Scalar, typename Particles = void>
class LevelSets
{
    struct NoParticles
    {
        explicit NoParticles(std::size_t) {}
        void resize(std::size_t) {}
        void free(std::size_t) {}
        void take(NoParticles&, auto const&, auto const&) {}
    };
    template<typename P>
    struct ParticlesOf
    {
        using type = core::LevelParticles<P>;
    };

public:
    static constexpr std::size_t dimension = opts.dimension;
    static constexpr bool tiled            = core::tiles_fields(opts.layout_mode);
    static constexpr bool has_particles    = !std::is_void_v<Particles>;
    using Particles_t = std::conditional_t<has_particles, ParticlesOf<Particles>,
                                           std::type_identity<NoParticles>>::type;

    using Arena     = LevelArena<opts.alloc_mode>;
    using Slice     = Arena::Slice;
    using Spec      = SetSpec<Scalar>;
    using Tiles     = LevelTileSet<dimension, tiled>;
    using Centering = Tiles::Centering;
    using Box_t     = damn::core::Box<int, dimension>;

    static constexpr std::size_t n_centerings = Tiles::n_centerings;

    // a field's place: its set, its index in the set, its centering's index (Tiles::index_of)
    struct Where
    {
        std::size_t set, field, centering;
    };

    // pops: the populations of a model with particles
    explicit LevelSets(std::vector<Spec> specs, std::size_t const pops = 0)
        : specs_{std::move(specs)}
        , particles_{pops}
    {
        for (std::size_t s = 0; s < specs_.size(); ++s)
        {
            arenas_.emplace_back(specs_[s].fields.size(), specs_[s].on_regrid == OnRegrid::move);
            for (std::size_t f = 0; f < specs_[s].fields.size(); ++f)
            {
                auto const c = Tiles::index_of(core::centering<dimension>(specs_[s].fields[f].qty));
                centered_[c] = true;
                if (!where_.emplace(specs_[s].fields[f].name, Where{s, f, c}).second)
                    throw std::runtime_error("LevelSets: " + specs_[s].fields[f].name
                                             + " in two sets");
            }
        }
    }

    // every set on the level's local patches (their layouts, in the level's order: patch p at
    //  slot p); the sets that grew keep their previous memory until release_previous
    template<typename Layout>
    void layout(std::vector<Layout> const& layouts)
    {
        auto const tiles = tiles_(layouts);
        slots_.assign(layouts.size(), Slot{});
        std::array<std::size_t, n_centerings> at{};
        for (std::size_t p = 0; p < layouts.size(); ++p)
        {
            set_(slots_[p], tiles, p);
            for (std::size_t c = 0; c < n_centerings; ++c)
                slots_[p].start[c] = at[c], at[c] += slots_[p].extent[c];
        }
        reserve_(*std::ranges::max_element(at));
        particles_.resize(slots_.size());
    }

    // more patches (a regrid's new ones) in the free space of every set, the patches there
    //  staying where they are: their slots, or none (nothing placed) if they do not all fit
    template<typename Layout>
    std::optional<std::vector<std::size_t>> place(std::vector<Layout> const& layouts)
    {
        auto const tiles = tiles_(layouts);
        std::vector<Slot> incoming(layouts.size());
        for (std::size_t i = 0; i < layouts.size(); ++i)
            set_(incoming[i], tiles, i);
        auto const slots = fit_(incoming);
        if (slots)
            particles_.resize(slots_.size());
        return slots;
    }

    // the slot's slices free again (a patch gone)
    void free(std::size_t const slot)
    {
        slots_[slot].live = false;
        particles_.free(slot);
    }

    MKN_KUL_FN_SIG_RET bool used(std::size_t const slot) const
    {
        return slot < slots_.size() and slots_[slot].live;
    }
    MKN_KUL_FN_SIG_RET std::size_t slots() const { return slots_.size(); }

    // the patches at those slots of other sets of the same specs (a regrid's new patches, laid
    //  out apart) brought in, a move set's values and their particle arrays with them: into the
    //  free space if they all fit, else every set packed (the patches here moved too, the memory
    //  grown if need be). Their slots here, in order; a patch here keeps its slot, its start may
    //  change (start())
    std::vector<std::size_t> take(LevelSets& other, std::vector<std::size_t> const& from)
    {
        if (other.specs_.size() != specs_.size())
            throw std::runtime_error("LevelSets::take: other sets");
        std::vector<Slot> incoming;
        for (auto const slot : from)
            incoming.push_back(other.slots_[slot]);

        std::vector<std::vector<typename Arena::Move>> moves(arenas_.size());
        auto const move_in = [&](std::size_t const i, Slot const& to) {
            for (std::size_t s = 0; s < arenas_.size(); ++s)
                for (std::size_t f = 0; f < arenas_[s].fields(); ++f)
                {
                    auto const c = centering_(s, f);
                    auto const from
                        = other.arenas_[s].slice(f, incoming[i].start[c], incoming[i].size[c]);
                    moves[s].push_back({f, from.data, to.start[c], from.size});
                }
        };

        auto slots = fit_(incoming);
        if (slots)
            for (std::size_t i = 0; i < slots->size(); ++i)
                move_in(i, slots_[(*slots)[i]]);
        else
        {
            slots = pack_(incoming, moves);
            for (std::size_t i = 0; i < slots->size(); ++i)
                move_in(i, slots_[(*slots)[i]]);
        }
        auto const capacity = std::max(capacity_, extent_());
        for (std::size_t s = 0; s < arenas_.size(); ++s)
            arenas_[s].move(capacity, moves[s]);
        capacity_ = capacity;
        particles_.resize(slots_.size());
        particles_.take(other.particles_, from, *slots);
        return *slots;
    }

    // set name's values, every patch's, to 0: one fill (LevelArena::zero)
    void zero(std::string const& name)
    {
        for (std::size_t s = 0; s < specs_.size(); ++s)
            if (specs_[s].name == name)
                return arenas_[s].zero();
        throw std::runtime_error("LevelSets: no set " + name);
    }

    void release_previous()
    {
        for (auto& arena : arenas_)
            arena.release_previous();
    }

    MKN_KUL_FN_SIG_RET bool has(std::string const& name) const { return where_.contains(name); }

    MKN_KUL_FN_SIG_RET Where where(std::string const& name) const
    {
        auto const it = where_.find(name);
        if (it == where_.end())
            throw std::runtime_error("LevelSets: no field " + name);
        return it->second;
    }

    // where the patch at slot starts in any field of centering c, from its region's start; its
    //  tile t's start
    MKN_KUL_FN_SIG_RET std::size_t start(std::size_t const slot, Centering const& c) const
    {
        return slots_[slot].start[Tiles::index_of(c)];
    }
    MKN_KUL_FN_SIG_RET std::size_t start(std::size_t const slot, std::size_t const tile,
                                         Centering const& c) const
    {
        auto const i = Tiles::index_of(c);
        return slots_[slot].start[i] + slots_[slot].tiles[i][tile];
    }
    // the patch at slot's tiles (untiled: its box alone)
    MKN_KUL_FN_SIG_RET std::vector<Box_t> const& tiles(std::size_t const slot) const
    {
        return slots_[slot].boxes;
    }

    // field name's slice on the patch at slot: its tiles' values (a tiled field's, each aligned)
    MKN_KUL_FN_SIG_RET Slice slice(std::string const& name, std::size_t const slot)
    {
        auto const w = where(name);
        return arenas_[w.set].slice(w.field, slots_[slot].start[w.centering],
                                    slots_[slot].size[w.centering]);
    }
    // field name's region as far as the live slots reach (size()): the patches' slices and the
    //  space between them, laid out as every other field's
    MKN_KUL_FN_SIG_RET Slice region(std::string const& name)
    {
        auto const w = where(name);
        return arenas_[w.set].slice(w.field, 0, size());
    }

    // values per field region: the furthest any live slot reaches (in any centering), and what
    //  a region holds without growing
    MKN_KUL_FN_SIG_RET std::size_t size() const { return std::min(extent_(), capacity_); }
    MKN_KUL_FN_SIG_RET std::size_t capacity() const { return capacity_; }

    // the level's particle arrays (a model with particles)
    MKN_KUL_FN_SIG_RET Particles_t& particles()
        requires(has_particles)
    {
        return particles_;
    }

    MKN_KUL_FN_SIG_RET std::vector<Spec> const& specs() const { return specs_; }
    MKN_KUL_FN_SIG_RET Arena& arena(std::size_t const s) { return arenas_[s]; }

private:
    static constexpr std::size_t none = std::numeric_limits<std::size_t>::max();

    // a patch's place, per centering: its start in every field's region, its values (size), the
    //  values it takes there (extent, aligned) and its tiles' starts from its own
    struct Slot
    {
        bool live = false;
        std::array<std::size_t, n_centerings> start{}, size{}, extent{};
        std::array<std::vector<std::size_t>, n_centerings> tiles{};
        std::vector<Box_t> boxes{};
    };

    static std::size_t aligned_(std::size_t const n)
    {
        return (n + Arena::align - 1) / Arena::align * Arena::align;
    }

    template<typename Layout>
    static Tiles tiles_(std::vector<Layout> const& layouts)
    {
        std::vector<Box_t> boxes;
        for (auto const& l : layouts)
            boxes.push_back(l.cells);
        return Tiles{boxes, Layout::ghost_width};
    }

    // slot as patch p of tiles, the centerings no field has taking nothing; a tiled field's
    //  size its tiles' each aligned (its tile set's, GridTileSet::values), untiled its values
    void set_(Slot& slot, Tiles const& tiles, std::size_t const p) const
    {
        slot.live        = true;
        auto const boxes = tiles.tiles(p);
        slot.boxes.assign(boxes.begin(), boxes.end());
        for (std::size_t c = 0; c < n_centerings; ++c)
        {
            if (!centered_[c])
                continue;
            auto const centering = Tiles::centering_of(c);
            auto const offsets   = tiles.offsets(centering, p);
            slot.tiles[c].assign(offsets.begin(), offsets.end());
            slot.extent[c] = tiles.slice(centering, p);
            slot.size[c]   = tiled ? slot.extent[c]
                                   : offsets[offsets.size() - 1]
                                         + tiles.shape(centering, p, boxes.size() - 1).values();
        }
    }

    MKN_KUL_FN_SIG_RET std::size_t centering_(std::size_t const s, std::size_t const f) const
    {
        return Tiles::index_of(core::centering<dimension>(specs_[s].fields[f].qty));
    }

    // the furthest any live slot reaches
    MKN_KUL_FN_SIG_RET std::size_t extent_() const
    {
        std::size_t end = 0;
        for (auto const& slot : slots_)
            if (slot.live)
                for (std::size_t c = 0; c < n_centerings; ++c)
                    end = std::max(end, slot.start[c] + slot.extent[c]);
        return end;
    }

    void reserve_(std::size_t const capacity)
    {
        for (auto& arena : arenas_)
            std::ignore = arena.reserve(capacity);
        capacity_ = std::max(capacity_, capacity);
    }

    // the lowest start in centering c's layout with n values free from it, none if there is none
    MKN_KUL_FN_SIG_RET std::size_t first_fit_(std::size_t const c, std::size_t const n) const
    {
        std::vector<std::pair<std::size_t, std::size_t>> used; // start, extent
        for (auto const& slot : slots_)
            if (slot.live)
                used.emplace_back(slot.start[c], slot.extent[c]);
        std::ranges::sort(used);
        std::size_t at = 0;
        for (auto const& [o, extent] : used)
        {
            if (o >= at + n)
                return at;
            at = std::max(at, o + extent);
        }
        return capacity_ >= at + n ? at : none;
    }

    // the n lowest slots no patch uses
    MKN_KUL_FN_SIG_RET std::vector<std::size_t> free_slots_(std::size_t const n) const
    {
        std::vector<std::size_t> slots;
        for (std::size_t slot = 0; slots.size() < n; ++slot)
            if (!used(slot))
                slots.push_back(slot);
        return slots;
    }

    // incoming in the free space, first fit per centering: their slots, or none (nothing
    //  placed) if they do not all fit
    std::optional<std::vector<std::size_t>> fit_(std::vector<Slot> incoming)
    {
        auto const slots = free_slots_(incoming.size());
        if (!slots.empty() and slots.back() >= slots_.size())
            slots_.resize(slots.back() + 1);
        for (std::size_t i = 0; i < incoming.size(); ++i)
        {
            for (std::size_t c = 0; c < n_centerings; ++c)
                if (incoming[i].start[c] = first_fit_(c, incoming[i].extent[c]);
                    incoming[i].start[c] == none)
                {
                    for (std::size_t j = 0; j < i; ++j) // undone
                        slots_[slots[j]].live = false;
                    return std::nullopt;
                }
            slots_[slots[i]] = std::move(incoming[i]);
        }
        return slots;
    }

    // every live slot packed down (in each centering's order) and the incoming after them: their
    //  slots; moves: the live slots' values to their new starts
    std::vector<std::size_t> pack_(std::vector<Slot> incoming,
                                   std::vector<std::vector<typename Arena::Move>>& moves)
    {
        std::array<std::size_t, n_centerings> at{};
        for (std::size_t c = 0; c < n_centerings; ++c)
        {
            std::vector<std::size_t> order;
            for (std::size_t s = 0; s < slots_.size(); ++s)
                if (slots_[s].live)
                    order.push_back(s);
            std::ranges::sort(order, {}, [&](auto const s) { return slots_[s].start[c]; });
            for (auto const s : order)
            {
                auto& slot = slots_[s];
                for (std::size_t a = 0; a < arenas_.size(); ++a)
                    for (std::size_t f = 0; f < arenas_[a].fields(); ++f)
                        if (centering_(a, f) == c)
                            moves[a].push_back({f, arenas_[a].slice(f, slot.start[c], 0).data,
                                                at[c], slot.size[c]});
                slot.start[c] = at[c];
                at[c] += slot.extent[c];
            }
        }
        auto const slots = free_slots_(incoming.size());
        if (!slots.empty() and slots.back() >= slots_.size())
            slots_.resize(slots.back() + 1);
        for (std::size_t i = 0; i < incoming.size(); ++i)
        {
            for (std::size_t c = 0; c < n_centerings; ++c)
                incoming[i].start[c] = at[c], at[c] += incoming[i].extent[c];
            slots_[slots[i]] = std::move(incoming[i]);
        }
        return slots;
    }

    std::vector<Spec> specs_;
    std::vector<Arena> arenas_;
    std::vector<Slot> slots_;
    std::array<bool, n_centerings> centered_{}; // per centering: a field has it
    std::unordered_map<std::string, Where> where_;
    std::size_t capacity_ = 0; // values per field region, every set's
    Particles_t particles_;
};

} // namespace plamn::models

#endif // PLAMN_MODELS_LEVEL_SETS_HPP
