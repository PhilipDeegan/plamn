#ifndef PLAMN_CORE_DATA_PARTICLES_LEVEL_PARTICLES_HPP
#define PLAMN_CORE_DATA_PARTICLES_LEVEL_PARTICLES_HPP

// a level's particle arrays: per array kind a vector, each slot's populations in it one after
//  another (slot s, population p at s * pops + p), slot for slot with the level's sets:
//  doc/core/data/particles/level_particles.md

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace plamn::core
{
// a population's arrays on a patch, by location: domain (in the patch's physical domain), patch
//  ghosts (from neighbour patches of the same level), level ghosts (from coarse to fine
//  boundaries: now, and at a coarser step's start and end)
enum class ParticleArray : std::uint8_t {
    domain,
    patch_ghost,
    level_ghost,
    level_ghost_old,
    level_ghost_new,
};
inline constexpr std::size_t particle_array_kinds = 5;
inline constexpr std::array<char const*, particle_array_kinds> particle_array_names{
    "domain", "patch_ghost", "level_ghost", "level_ghost_old", "level_ghost_new"};

template<typename Particles>
class LevelParticles
{
public:
    explicit LevelParticles(std::size_t const pops = 0)
        : pops_{pops}
    {
    }

    // the slots there are: the arrays of new ones unmade, of the others kept where they are
    //  (the vectors' growth moves the arrays, not their particles)
    void resize(std::size_t const slots)
    {
        for (auto& arrays : arrays_)
            arrays.resize(slots * pops_);
    }

    // the slot's arrays, every population's, made by make(array, pop)
    void make(std::size_t const slot, auto&& make)
    {
        check_(slot);
        for (std::size_t a = 0; a < particle_array_kinds; ++a)
            for (std::size_t p = 0; p < pops_; ++p)
                arrays_[a][slot * pops_ + p].emplace(make(static_cast<ParticleArray>(a), p));
    }

    // the slot's arrays gone (their particles freed)
    void free(std::size_t const slot)
    {
        check_(slot);
        for (auto& arrays : arrays_)
            for (std::size_t p = 0; p < pops_; ++p)
                arrays[slot * pops_ + p].reset();
    }

    // other's arrays at its slots from moved to slots to here (the same populations, slots there
    //  are): no throw (damn::amr::SlotStore)
    void take(LevelParticles& other, std::vector<std::size_t> const& from,
              std::vector<std::size_t> const& to) noexcept
    {
        static_assert(std::is_nothrow_move_assignable_v<std::optional<Particles>>);
        assert(other.pops_ == pops_);
        for (std::size_t i = 0; i < from.size(); ++i)
        {
            assert(to[i] < slots() and from[i] < other.slots());
            for (std::size_t a = 0; a < particle_array_kinds; ++a)
                for (std::size_t p = 0; p < pops_; ++p)
                    arrays_[a][to[i] * pops_ + p]
                        = std::exchange(other.arrays_[a][from[i] * pops_ + p], std::nullopt);
        }
    }

    MKN_KUL_FN_SIG_RET Particles& at(ParticleArray const array, std::size_t const slot,
                                     std::size_t const pop)
    {
        auto& particles = arrays_[static_cast<std::size_t>(array)][slot * pops_ + pop];
        if (!particles)
            throw std::runtime_error("LevelParticles: no arrays at this slot");
        return *particles;
    }

    MKN_KUL_FN_SIG_RET bool made(std::size_t const slot) const
    {
        return pops_ > 0 and slot * pops_ < arrays_[0].size()
               and arrays_[0][slot * pops_].has_value();
    }
    MKN_KUL_FN_SIG_RET std::size_t pops() const { return pops_; }

    // fn(array kind, particles) for every made array, every slot's, every population's
    void for_each(auto&& fn) const
    {
        for (std::size_t a = 0; a < particle_array_kinds; ++a)
            for (auto const& particles : arrays_[a])
                if (particles)
                    fn(static_cast<ParticleArray>(a), *particles);
    }
    MKN_KUL_FN_SIG_RET std::size_t slots() const { return pops_ ? arrays_[0].size() / pops_ : 0; }

private:
    void check_(std::size_t const slot) const
    {
        if (slot >= slots())
            throw std::runtime_error("LevelParticles: no slot " + std::to_string(slot));
    }

    std::size_t pops_;
    std::array<std::vector<std::optional<Particles>>, particle_array_kinds> arrays_;
};

// one population's arrays on one patch, as an ion population sees them: where they are in the
//  level's arrays, looked up on access (valid while the level's vectors grow or move)
template<typename Particles>
struct PopulationParticles
{
    LevelParticles<Particles>* level = nullptr;
    std::size_t slot = 0, pop = 0;

    void setBuffer(PopulationParticles const* const source)
    {
        *this = source ? *source : PopulationParticles{};
    }
    MKN_KUL_FN_SIG_RET bool isUsable() const { return level != nullptr; }
    MKN_KUL_FN_SIG_RET bool isSettable() const { return true; }

    MKN_KUL_FN_SIG_RET Particles& operator()(ParticleArray const array) const
    {
        if (!level)
            throw std::runtime_error("PopulationParticles: not set");
        return level->at(array, slot, pop);
    }
};

} // namespace plamn::core

#endif // PLAMN_CORE_DATA_PARTICLES_LEVEL_PARTICLES_HPP
