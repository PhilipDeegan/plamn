#ifndef PLAMN_MODELS_LEVEL_SETS_HPP
#define PLAMN_MODELS_LEVEL_SETS_HPP

// a model's sets on a level: an arena per set, laid out together on the level's local patches,
//  and where each field is by name, for the patches' views; a model with particles: the level's
//  particle arrays, slot for slot: doc/models/level_sets.md

#include "plamn/core/data/particles/level_particles.hpp"

#include "plamn/models/level_arena.hpp"
#include "plamn/models/set_spec.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cstddef>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace plamn::models
{
// Particles: the model's particle arrays' type, void without particles
template<auto alloc_mode, typename Scalar, typename Particles = void>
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
    static constexpr bool has_particles = !std::is_void_v<Particles>;
    using Particles_t                   = std::conditional_t<has_particles, ParticlesOf<Particles>,
                                                             std::type_identity<NoParticles>>::type;

    using Arena = LevelArena<alloc_mode>;
    using Slice = Arena::Slice;
    using Spec  = SetSpec<Scalar>;

    // a field's place: its set, its index in the set
    struct Where
    {
        std::size_t set, field;
    };

    // pops: the populations of a model with particles
    explicit LevelSets(std::vector<Spec> specs, std::size_t const pops = 0)
        : specs_{std::move(specs)}
        , arenas_(specs_.size())
        , particles_{pops}
    {
        for (std::size_t s = 0; s < specs_.size(); ++s)
            for (std::size_t f = 0; f < specs_[s].fields.size(); ++f)
                if (!where_.emplace(specs_[s].fields[f].name, Where{s, f}).second)
                    throw std::runtime_error("LevelSets: " + specs_[s].fields[f].name
                                             + " in two sets");
    }

    // every set on the level's local patches (their layouts, in the level's order), a field's
    //  slice values(layout, qty) long (a tiled field's: its tiles'); the sets that grew keep
    //  their previous memory until release_previous (LevelArena)
    template<typename Layout>
    void layout(std::vector<Layout> const& layouts, auto&& values)
    {
        for (std::size_t s = 0; s < specs_.size(); ++s)
            std::ignore = arenas_[s].layout(specs_[s], layouts, values);
        used_.assign(layouts.size(), true);
        particles_.resize(used_.size());
    }

    template<typename Layout>
    void layout(std::vector<Layout> const& layouts) // a field's slice its alloc_shape (untiled)
    {
        for (std::size_t s = 0; s < specs_.size(); ++s)
            std::ignore = arenas_[s].layout(specs_[s], layouts);
        used_.assign(layouts.size(), true);
        particles_.resize(used_.size());
    }

    // more patches (a regrid's new ones) in the free space of every set, the patches there
    //  staying where they are: their slots, or none (nothing placed) if they do not all fit
    template<typename Layout>
    std::optional<std::vector<std::size_t>> place(std::vector<Layout> const& layouts, auto&& values)
    {
        auto const slots = free_slots_(layouts.size());
        for (std::size_t s = 0; s < specs_.size(); ++s)
            for (std::size_t i = 0; i < layouts.size(); ++i)
            {
                std::vector<std::size_t> sizes;
                for (auto const& field : specs_[s].fields)
                    sizes.push_back(values(layouts[i], field.qty));
                if (!arenas_[s].place(slots[i], sizes))
                {
                    for (std::size_t r = 0; r <= s; ++r) // undone
                        for (std::size_t j = 0; j < (r < s ? layouts.size() : i); ++j)
                            arenas_[r].free(slots[j]);
                    return std::nullopt;
                }
            }
        for (auto const slot : slots)
            use_(slot);
        return slots;
    }

    // the slot's slices free again (a patch gone)
    void free(std::size_t const slot)
    {
        for (auto& arena : arenas_)
            arena.free(slot);
        particles_.free(slot);
        used_[slot] = false;
    }

    MKN_KUL_FN_SIG_RET bool used(std::size_t const slot) const
    {
        return slot < used_.size() and used_[slot];
    }
    MKN_KUL_FN_SIG_RET std::size_t slots() const { return used_.size(); }

    // the patches at those slots of other sets of the same specs (a regrid's new patches, laid
    //  out apart) brought in, a move set's values and their particle arrays with them: into the
    //  free space if they all fit, else every set packed (the patches here moved too, the memory
    //  grown if need be). Their slots here, in order; a patch here keeps its slot, its slices may
    //  move (slice())
    std::vector<std::size_t> take(LevelSets& other, std::vector<std::size_t> const& from)
    {
        if (other.specs_.size() != specs_.size())
            throw std::runtime_error("LevelSets::take: other sets");
        auto const slots = free_slots_(from.size());
        std::vector<std::vector<typename Arena::Incoming>> incoming(specs_.size());
        bool fits = true;
        for (std::size_t s = 0; s < specs_.size(); ++s)
        {
            auto& theirs = other.arenas_[s];
            for (std::size_t i = 0; i < from.size(); ++i)
            {
                typename Arena::Incoming in{slots[i], {}, {}};
                for (std::size_t f = 0; f < theirs.fields(); ++f)
                {
                    auto const slice = theirs.slice(f, from[i]);
                    in.sizes.push_back(slice.size);
                    in.from.push_back(slice);
                }
                incoming[s].push_back(std::move(in));
            }
        }
        std::vector<std::size_t> placed(specs_.size(), 0); // per set, incoming placed
        for (std::size_t s = 0; s < specs_.size() and fits; ++s)
            for (auto const& in : incoming[s])
            {
                if (!arenas_[s].place(in.slot, in.sizes))
                {
                    fits = false;
                    break;
                }
                ++placed[s];
            }
        if (fits)
            for (std::size_t s = 0; s < specs_.size(); ++s)
                arenas_[s].move_in(incoming[s]);
        else
            for (std::size_t s = 0; s < specs_.size(); ++s)
            {
                for (std::size_t i = 0; i < placed[s]; ++i) // undone, then packed with the rest
                    arenas_[s].free(incoming[s][i].slot);
                arenas_[s].pack(incoming[s]);
            }
        for (auto const slot : slots)
            use_(slot);
        particles_.take(other.particles_, from, slots);
        return slots;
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

    // field name's slice on the patch at slot
    MKN_KUL_FN_SIG_RET Slice slice(std::string const& name, std::size_t const slot)
    {
        auto const w = where(name);
        return arenas_[w.set].slice(w.field, slot);
    }

    // the level's particle arrays (a model with particles)
    MKN_KUL_FN_SIG_RET Particles_t& particles()
        requires(has_particles)
    {
        return particles_;
    }

    MKN_KUL_FN_SIG_RET std::vector<Spec> const& specs() const { return specs_; }
    MKN_KUL_FN_SIG_RET Arena& arena(std::size_t const s) { return arenas_[s]; }

private:
    // the n lowest slots no patch uses
    MKN_KUL_FN_SIG_RET std::vector<std::size_t> free_slots_(std::size_t const n) const
    {
        std::vector<std::size_t> slots;
        for (std::size_t slot = 0; slots.size() < n; ++slot)
            if (!used(slot))
                slots.push_back(slot);
        return slots;
    }
    void use_(std::size_t const slot)
    {
        if (slot >= used_.size())
        {
            used_.resize(slot + 1, false);
            particles_.resize(used_.size());
        }
        used_[slot] = true;
    }

    std::vector<Spec> specs_;
    std::vector<Arena> arenas_;
    std::vector<bool> used_; // per slot: a patch's
    std::unordered_map<std::string, Where> where_;
    Particles_t particles_;
};

} // namespace plamn::models

#endif // PLAMN_MODELS_LEVEL_SETS_HPP
