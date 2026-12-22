#ifndef PLAMN_SIMULATOR_DECOUPLING_HPP
#define PLAMN_SIMULATOR_DECOUPLING_HPP

// a level's cells decoupled from its finer level, chopped apart from the coupled ones:
//  doc/simulator/decoupling.md, damn's doc/amr/decompose.md#coupling

#include "damn/amr/coupling.hpp"
#include "damn/core/one_of.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

namespace plamn
{
enum class DecouplingMode : std::uint8_t { none, band };
} // namespace plamn

template<>
struct mkn::kul::dao::names<plamn::DecouplingMode>
{
    static constexpr char const* of[] = {"none", "band"};
};

namespace plamn
{
// every patch as chopped, none told apart
struct DecouplingNone
{
    void validate() const {}
};

// coupled: within band cells of the finer level (coarsened), band < 0: the model's interpolation
//  ghost width + 1; edge: the cells around them where stale in-step ghosts stop
struct DecouplingBand
{
    int band = -1;
    int edge = 0;

    void validate() const
    {
        if (edge < 0)
            throw std::runtime_error("plamn decoupling: band/edge 0 or above");
    }
};

using DecouplingSpec = damn::core::OneOf<DecouplingMode, DecouplingNone, DecouplingBand>;

// amr: the dict's "simulation/AMR". Its "decoupling" (mode, then band's tree); none: none
template<typename Dict>
DecouplingSpec decoupling_from(Dict const& amr)
{
    auto spec = DecouplingSpec::of<DecouplingMode::none>();
    if (!amr.contains("decoupling"))
        return spec;
    auto const& d = amr["decoupling"];
    if (d.contains("band"))
    {
        auto const& b = d["band"];
        spec.set<DecouplingMode::band>(
            {.band = b["band"].template to<int>(), .edge = b["edge"].template to<int>()});
    }
    std::string const mode = d["mode"];
    spec.select(mode);
    spec([](auto const& dao) { dao.validate(); });
    return spec;
}

// damn's coupling of a spec, band < 0 given the model's (interpolation ghost width + 1)
inline damn::amr::Coupling coupling_of(DecouplingSpec const& spec, int const model_band)
{
    if (spec.mode != DecouplingMode::band)
        return {};
    auto const& b = spec.get<DecouplingMode::band>();
    return {.band = b.band < 0 ? model_band : b.band, .edge = b.edge};
}
} // namespace plamn

#endif /*PLAMN_SIMULATOR_DECOUPLING_HPP*/
