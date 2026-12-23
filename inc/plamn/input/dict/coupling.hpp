#ifndef PLAMN_INPUT_DICT_COUPLING_HPP
#define PLAMN_INPUT_DICT_COUPLING_HPP

#include "plamn/input/coupling.hpp"
#include "plamn/input/decoupling.hpp"
#include "plamn/input/def.hpp"
#include "plamn/input/dict/reader.hpp"

#include "mkn/kul/dao.hpp"
#include "mkn/kul/dao/one_of.hpp"

#include <cstddef>
#include <optional>
#include <string>

// how levels of different models couple, and a level's cells decoupled from its finer level,
//  from simulation/AMR/coupling and simulation/AMR/decoupling (input/dict/reader.hpp)
namespace plamn::input::dict
{

// each piece by its name (plamn/coupling.py writes them), band_cells an int; missing: the default
inline Coupling coupling(Reader& r)
{
    std::string const c = simulation + "AMR/coupling/";
    Coupling coupling;
    auto const named = [&](char const* key, auto& field) {
        if (auto const v = r.maybe<std::string>(c + key))
            mkn::kul::dao::parse(*v, field, c + key);
    };
    named("feedback", coupling.feedback);
    named("area", coupling.area);
    named("reflux", coupling.reflux);
    named("pressure", coupling.pressure);
    named("mass", coupling.mass);
    named("momentum", coupling.momentum);
    named("energy", coupling.energy);
    named("timing", coupling.timing);
    if (auto const n = r.maybe<int>(c + "band_cells"))
    {
        if (*n < 1) // before it is a size_t
            input::detail::fail(c + "band_cells " + std::to_string(*n) + ": at least 1");
        coupling.band_cells = static_cast<std::size_t>(*n);
    }
    return coupling;
}

// mode, then band's band and edge (plamn/decoupling.py), as the python writes them: a band tree
//  both, any of it the mode; none given: none
inline Decoupling decoupling(Reader& r)
{
    std::string const d = simulation + "AMR/decoupling/";
    auto decoupling     = Decoupling::of<DecouplingMode::none>();
    auto const band     = r.maybe<int>(d + "band/band");
    auto const edge     = r.maybe<int>(d + "band/edge");
    auto const mode     = r.maybe<std::string>(d + "mode");
    if (!mode)
    {
        if (band or edge)
            input::detail::fail(d + "mode: required with a band tree");
        return decoupling;
    }
    if (band or edge)
    {
        if (!band or !edge)
            input::detail::fail(d + "band: both band and edge");
        decoupling.set<DecouplingMode::band>({.band = *band, .edge = *edge});
    }
    decoupling.select(*mode);
    return decoupling;
}

} // namespace plamn::input::dict

#endif /* PLAMN_INPUT_DICT_COUPLING_HPP */
