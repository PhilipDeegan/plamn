#ifndef PLAMN_CORE_DATA_PARTICLES_PARTICLES_DETAIL_HPP
#define PLAMN_CORE_DATA_PARTICLES_PARTICLES_DETAIL_HPP

#include "mkn/kul/string.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/data/particles/arrays/particles_pc.hpp"
#include "plamn/core/data/particles/arrays/particles_tiled.hpp"
#include "plamn/core/data/particles/arrays/particles_pc_ts.hpp"
#include "plamn/core/data/particles/arrays/particles_cm_ts.hpp"
#include "plamn/core/data/particles/arrays/particles_aos.hpp"
#include "plamn/core/data/particles/arrays/particles_soa.hpp"
#include "plamn/core/data/particles/arrays/particles_soa_chunked.hpp"
#include "plamn/core/data/particles/arrays/particles_aos4soa_chunked.hpp"
#include "magic_enum/magic_enum.hpp"
#include "magic_enum/magic_enum_switch.hpp"  // IWYU pragma: keep
#include "magic_enum/magic_enum_utility.hpp" // IWYU pragma: keep

#include <string_view>
#include <type_traits>
#include <cstddef>
#include <cstdint>

namespace damn
{
enum class AllocatorMode : std::uint16_t;
} // namespace damn


namespace plamn::core
{
template<auto opts>
class Particles;


// what the AoS impls are templated on: layout/storage independent, so every layout over
// AoS of the same dim/alloc shares one impl type
struct ParticlesTypeOptions
{
    std::size_t dim;
    damn::AllocatorMode alloc_mode;
};


namespace detail
{
    // void == layout has no impl for this storage mode
    template<auto opts, typename Vector, typename Span>
    using by_storage = std::conditional_t<opts.storage_mode == StorageMode::VECTOR, Vector,
                                          std::conditional_t<opts.storage_mode == StorageMode::SPAN,
                                                             Span, void>>;

    // tiled / per-cell layouts: a container of Particles of an inner layout
    template<auto opts, LayoutMode inner, template<typename> typename Wrap,
             template<typename> typename Vector, template<typename> typename Span,
             typename Inner = Particles<opts.with_layout(inner)>>
    using nested = std::conditional_t<opts.storage_mode == StorageMode::ARRAY, void,
                                      Wrap<by_storage<opts, Vector<Inner>, Span<Inner>>>>;

    template<typename T>
    auto constexpr static id = std::type_identity<T>{};

    // one array: its storage and index mutator (mapped / chunked / none)
    template<auto opts, auto o>
    consteval auto resolve_flat()
    {
        auto constexpr parts = parts_of(opts.layout_mode);
        auto constexpr d     = opts.dim;
        auto constexpr am    = opts.alloc_mode;
        using enum Mutator;

        if constexpr (parts.storage == Storage::AoS and parts.mutators.has(mapped))
            return id<by_storage<opts, AoSMappedParticles<AoSMappedVector, o>,
                                 AoSMappedParticles<AoSMappedSpan, o>>>;
        else if constexpr (parts.storage == Storage::AoS and parts.mutators.has(chunked))
            return id<by_storage<opts, AoS4SoAChunkedParticles<AoS4SoAChunkedVector, o>,
                                 AoS4SoAChunkedParticles<AoS4SoAChunkedSpan, o>>>;
        else if constexpr (parts.storage == Storage::AoS)
            return id<by_storage<opts, AoSParticles<AoSVector, o>, AoSParticles<AoSSpan, o>>>;
        else if constexpr (parts.mutators.has(chunked))
            return id<by_storage<opts, SoAChunkedParticles<SoAChunkedVector<d, am>>,
                                 SoAChunkedParticles<SoAChunkedSpan<d, am>>>>;
        else
            return id<
                by_storage<opts, SoAParticles<SoAVector<d, am>>, SoAParticles<SoASpan<d, am>>>>;
    }

    // the outermost mutator first: containers (tiled, per_cell) hold Particles of the layout
    //  without it
    template<auto opts, auto o>
    consteval auto resolve()
    {
        auto constexpr lm = opts.layout_mode;
        using enum Mutator;

        if constexpr (is_tiled(lm))
        {
            auto constexpr inner = without(lm, tiled);
            if constexpr (is_per_cell(inner))
                return id<nested<opts, inner, PCTileSetParticles, PCTileSetVector, PCTileSetSpan>>;
            else if constexpr (is_mapped(inner))
                return id<nested<opts, inner, MappedTileSetParticles, MappedTileSetVector,
                                 MappedTileSetSpan>>;
            else
                return id<nested<opts, inner, TileSetParticles, TileSetVector, TileSetSpan>>;
        }
        else if constexpr (is_per_cell(lm))
            return id<
                nested<opts, without(lm, per_cell), PerCellParticles, PerCellVector, PerCellSpan>>;
        else
            return resolve_flat<opts, o>();
    }

} // namespace detail


template<auto opts, auto o = ParticlesTypeOptions{opts.dim, opts.alloc_mode}>
class ParticlesResolver
{
public:
    using value_type = decltype(detail::resolve<opts, o>())::type;
    static_assert(!std::is_void_v<value_type>, "storage mode not supported for this layout");

    struct strings;

    auto static constexpr type_id = strings::type_id;
};

template<auto opts, auto o>
struct ParticlesResolver<opts, o>::strings
{
    std::string_view static constexpr alloc_mode   = magic_enum::enum_name(opts.alloc_mode);
    std::string_view static constexpr layout_mode  = magic_enum::enum_name(opts.layout_mode);
    std::string_view static constexpr storage_mode = magic_enum::enum_name(opts.storage_mode);
    std::string_view static constexpr cma          = ",";
    std::string_view static constexpr _dim = mkn::kul::to_string_view_v<std::size_t, opts.dim>;

    auto static constexpr type_id
        = mkn::kul::join_string_views_v<_dim, cma, layout_mode, cma, alloc_mode, cma, storage_mode,
                                        cma>;
};


template<auto opts>
using ResolvedParticles_t = ParticlesResolver<opts>::value_type;



// visit every particle: tiles and cells are walked into, flat layouts iterated directly
template<typename Particles_t>
void per_particle(Particles_t& particles, auto const& fn)
{
    using enum LayoutMode;
    if constexpr (is_tiled(Particles_t::layout_mode))
        for (auto& tile : particles())
            per_particle(tile(), fn);
    else if constexpr (is_per_cell(Particles_t::layout_mode))
        for (auto& cell : particles())
            per_particle(cell, fn);
    else
        for (auto& p : particles)
            fn(p);
}


} // namespace plamn::core


#endif /*PLAMN_CORE_DATA_PARTICLES_PARTICLES_DETAIL_HPP*/
