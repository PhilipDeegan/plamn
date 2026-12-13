#ifndef PLAMN_CORE_DATA_PARTICLES_PARTICLES_LAYOUT_HPP
#define PLAMN_CORE_DATA_PARTICLES_PARTICLES_LAYOUT_HPP

#include <array>
#include <cstdint>

// A particle layout is a storage (how one array holds its particles) plus mutators on top of it,
//  nested in a fixed order: tiled > per_cell > mapped | chunked > storage. LayoutMode names the
//  combinations in use (python, module names, tests): see doc/core/data/particles/layout.md

namespace plamn::core
{

enum class LayoutMode : std::uint16_t {
    AoS = 0,
    AoSMapped,       // 1
    AoSCMTS,         // 2
    AoSTS,           // 3 - tiled AoS (MHD only builds: tiled fields without particles)
    AoSPC,           // 4
    SoA,             // 5
    SoATS,           // 6
    AoSPCTS,         // 7
    SoAChunked,      // 8
    AoS4SoAChunked,  // 9 - pushed staged as SoA blocks
    SoAChunkedWinTS, // 10 - tiles of SoAChunked particles, windows on untiled fields
};

enum class Storage : std::uint8_t {
    AoS, // an array of Particle
    SoA, // a column per component: weight, iCell[dim], delta[dim], v[3]
};

enum class Mutator : std::uint8_t {
    mapped   = 1 << 0, // a cell map beside the array
    chunked  = 1 << 1, // the array sorted by cell, per cell chunks with gaps between them
    per_cell = 1 << 2, // a container: an array per cell
    tiled    = 1 << 3, // a container: an array per tile
};

struct Mutators
{
    std::uint8_t bits = 0;

    bool constexpr has(Mutator m) const { return bits & static_cast<std::uint8_t>(m); }
    bool constexpr empty() const { return bits == 0; }
    auto constexpr operator<=>(Mutators const&) const = default;
};

Mutators constexpr operator|(Mutators a, Mutator m);
Mutators constexpr operator|(Mutator a, Mutator b);
Mutators constexpr without(Mutators ms, Mutator m);

struct LayoutParts
{
    Storage storage;
    Mutators mutators;

    auto constexpr operator<=>(LayoutParts const&) const = default;
};

LayoutParts constexpr parts_of(LayoutMode lm);
Storage constexpr storage_of(LayoutMode lm);
Mutators constexpr mutators_of(LayoutMode lm);

// the preset of these parts: a combination without one fails to compile
LayoutMode constexpr layout_of(LayoutParts parts);

// lm with mutator m taken off: a container's inner layout
LayoutMode constexpr without(LayoutMode lm, Mutator m);


bool constexpr is_tiled(LayoutMode lm);
// the fields tiled with the particles' tiles (each tile its fields, ghosts overlapping); a tiled
//  layout over untiled fields has its tiles as windows on the patch's fields
bool constexpr tiles_fields(LayoutMode lm);
bool constexpr is_per_cell(LayoutMode lm);
bool constexpr is_chunked(LayoutMode lm);
bool constexpr is_mapped(LayoutMode lm);

// one flat array of columns: SoA storage in no container
bool constexpr is_soa(LayoutMode lm);

// tiles of plain arrays (no index inside a tile)
bool constexpr is_tiled_flat(LayoutMode lm);

// a refine's particle split runs on the device, its allocator a GPU one (plamn::amr's
//  ParticleSplitter; any other layout splits on the host there: DAMN_SUBOPTIMAL)
bool constexpr splits_on_device(LayoutMode lm);




Mutators constexpr operator|(Mutators a, Mutator m)
{
    return {static_cast<std::uint8_t>(a.bits | static_cast<std::uint8_t>(m))};
}

Mutators constexpr operator|(Mutator a, Mutator b)
{
    return Mutators{} | a | b;
}

Mutators constexpr without(Mutators ms, Mutator m)
{
    return {static_cast<std::uint8_t>(ms.bits & ~static_cast<std::uint8_t>(m))};
}


namespace detail
{
    struct LayoutPreset
    {
        LayoutMode mode;
        LayoutParts parts;
        bool tiled_fields = false;
        bool device_split = false; // splits_on_device
    };

    auto constexpr static layout_presets = std::array{
        LayoutPreset{LayoutMode::AoS, {Storage::AoS, {}}},
        LayoutPreset{LayoutMode::AoSMapped, {Storage::AoS, Mutators{} | Mutator::mapped}},
        LayoutPreset{LayoutMode::AoSCMTS, {Storage::AoS, Mutator::tiled | Mutator::mapped}, true},
        LayoutPreset{LayoutMode::AoSTS, {Storage::AoS, Mutators{} | Mutator::tiled}, true},
        LayoutPreset{LayoutMode::AoSPC, {Storage::AoS, Mutators{} | Mutator::per_cell}},
        LayoutPreset{LayoutMode::SoA, {Storage::SoA, {}}},
        LayoutPreset{LayoutMode::SoATS, {Storage::SoA, Mutators{} | Mutator::tiled}, true},
        LayoutPreset{LayoutMode::AoSPCTS, {Storage::AoS, Mutator::tiled | Mutator::per_cell}, true},
        LayoutPreset{
            LayoutMode::SoAChunked, {Storage::SoA, Mutators{} | Mutator::chunked}, false, true},
        LayoutPreset{LayoutMode::AoS4SoAChunked, {Storage::AoS, Mutators{} | Mutator::chunked}},
        LayoutPreset{LayoutMode::SoAChunkedWinTS,
                     {Storage::SoA, Mutator::tiled | Mutator::chunked},
                     false,
                     true},
    };

    bool consteval presets_round_trip()
    {
        for (auto const& preset : layout_presets)
            for (auto const& other : layout_presets)
                if (preset.mode != other.mode and preset.parts == other.parts)
                    return false;
        return true;
    }
    static_assert(presets_round_trip(), "two presets with the same storage and mutators");

    bool consteval tiled_fields_are_tiled()
    {
        for (auto const& preset : layout_presets)
            if (preset.tiled_fields and !preset.parts.mutators.has(Mutator::tiled))
                return false;
        return true;
    }
    static_assert(tiled_fields_are_tiled(), "tiled fields without tiled particles");
} // namespace detail


LayoutParts constexpr parts_of(LayoutMode lm)
{
    for (auto const& preset : detail::layout_presets)
        if (preset.mode == lm)
            return preset.parts;
    throw "LayoutMode without a preset"; // in a constant expression: a compile error
}

Storage constexpr storage_of(LayoutMode lm)
{
    return parts_of(lm).storage;
}

Mutators constexpr mutators_of(LayoutMode lm)
{
    return parts_of(lm).mutators;
}

LayoutMode constexpr layout_of(LayoutParts parts)
{
    for (auto const& preset : detail::layout_presets)
        if (preset.parts == parts)
            return preset.mode;
    throw "no LayoutMode for these storage and mutators"; // likewise
}

LayoutMode constexpr without(LayoutMode lm, Mutator m)
{
    auto const parts = parts_of(lm);
    return layout_of({parts.storage, without(parts.mutators, m)});
}

bool constexpr is_tiled(LayoutMode lm)
{
    return mutators_of(lm).has(Mutator::tiled);
}

bool constexpr tiles_fields(LayoutMode lm)
{
    for (auto const& preset : detail::layout_presets)
        if (preset.mode == lm)
            return preset.tiled_fields;
    throw "LayoutMode without a preset";
}
bool constexpr is_per_cell(LayoutMode lm)
{
    return mutators_of(lm).has(Mutator::per_cell);
}

bool constexpr is_chunked(LayoutMode lm)
{
    return mutators_of(lm).has(Mutator::chunked);
}

bool constexpr is_mapped(LayoutMode lm)
{
    return mutators_of(lm).has(Mutator::mapped);
}

bool constexpr is_soa(LayoutMode lm)
{
    return storage_of(lm) == Storage::SoA and not is_tiled(lm) and not is_per_cell(lm);
}

bool constexpr is_tiled_flat(LayoutMode lm)
{
    return mutators_of(lm) == (Mutators{} | Mutator::tiled);
}

bool constexpr splits_on_device(LayoutMode lm)
{
    for (auto const& preset : detail::layout_presets)
        if (preset.mode == lm)
            return preset.device_split;
    throw "LayoutMode without a preset";
}

} // namespace plamn::core


#endif /* PLAMN_CORE_DATA_PARTICLES_PARTICLES_LAYOUT_HPP */
