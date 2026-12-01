#ifndef PLAMN_MODELS_LEVEL_SETS_HPP
#define PLAMN_MODELS_LEVEL_SETS_HPP

// a model's sets on a level: an arena per set, laid out together on the level's local patches,
//  and where each field is by name, for the patches' views: doc/models/level_sets.md

#include "plamn/models/level_arena.hpp"
#include "plamn/models/set_spec.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cstddef>
#include <format>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace plamn::models
{
template<auto alloc_mode, typename Scalar>
class LevelSets
{
public:
    using Arena = LevelArena<alloc_mode>;
    using Slice = Arena::Slice;
    using Spec  = SetSpec<Scalar>;

    // a field's place: its set, its index in the set
    struct Where
    {
        std::size_t set, field;
    };

    explicit LevelSets(std::vector<Spec> specs)
        : specs_{std::move(specs)}
        , arenas_(specs_.size())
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
    }

    template<typename Layout>
    void layout(std::vector<Layout> const& layouts) // a field's slice its alloc_shape (untiled)
    {
        for (std::size_t s = 0; s < specs_.size(); ++s)
            std::ignore = arenas_[s].layout(specs_[s], layouts);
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

    // field name's slice on local patch p
    MKN_KUL_FN_SIG_RET Slice slice(std::string const& name, std::size_t const p)
    {
        auto const w = where(name);
        return arenas_[w.set].slice(w.field, p);
    }

    MKN_KUL_FN_SIG_RET std::vector<Spec> const& specs() const { return specs_; }
    MKN_KUL_FN_SIG_RET Arena& arena(std::size_t const s) { return arenas_[s]; }

private:
    std::vector<Spec> specs_;
    std::vector<Arena> arenas_;
    std::unordered_map<std::string, Where> where_;
};

} // namespace plamn::models

#endif // PLAMN_MODELS_LEVEL_SETS_HPP
