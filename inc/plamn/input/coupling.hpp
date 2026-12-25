#ifndef PLAMN_INPUT_COUPLING_HPP
#define PLAMN_INPUT_COUPLING_HPP

#include "plamn/input/def.hpp"

#include "mkn/kul/dao.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <tuple>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

// what a model boundary feeds back, the hybrid level over an MHD level into it (doc/input.md,
//  doc/simulator/coupling.md, #238)
namespace plamn::input::coupling
{

enum class Feedback : std::uint8_t { none, sync, reflux, sync_and_reflux };
// where the reflux acts (the sync always covers every cell under the hybrid level): the level's
//  border faces / edges, a band of band_cells coarse cells along it, the whole level
enum class Area : std::uint8_t { boundary, band, level };
enum class Reflux : std::uint8_t { redo_step, band_correction };
// the ions' pressure as MHD gets it, P = Pi + Pe: trace, Pi = tr(M - rho V V) / 3; tensor, the
//  full tensor where it enters a flux (a sync's scalar: the trace's); three_halves, the thermal
//  energy tr(M - rho V V) / 2 + Pe / (gamma - 1) (the trace's at gamma 5 / 3)
enum class Pressure : std::uint8_t { trace, tensor, three_halves };
enum class MassFlux : std::uint8_t { moments, particle_crossings };
enum class Momentum : std::uint8_t { with_pe, without_pe };
enum class Energy : std::uint8_t { none, poynting_enthalpy };
// the hybrid's fluxes summed per substep (E is always its substep's average): its moments at the
//  substep's end, or the mean of its start's and end's
enum class Timing : std::uint8_t { end_of_substep, substep_average };

} // namespace plamn::input::coupling


template<>
struct mkn::kul::dao::names<plamn::input::coupling::Feedback>
{
    static constexpr std::string_view of[] = {"none", "sync", "reflux", "sync_and_reflux"};
};
template<>
struct mkn::kul::dao::names<plamn::input::coupling::Area>
{
    static constexpr std::string_view of[] = {"boundary", "band", "level"};
};
template<>
struct mkn::kul::dao::names<plamn::input::coupling::Reflux>
{
    static constexpr std::string_view of[] = {"redo_step", "band_correction"};
};
template<>
struct mkn::kul::dao::names<plamn::input::coupling::Pressure>
{
    static constexpr std::string_view of[] = {"trace", "tensor", "three_halves"};
};
template<>
struct mkn::kul::dao::names<plamn::input::coupling::MassFlux>
{
    static constexpr std::string_view of[] = {"moments", "particle_crossings"};
};
template<>
struct mkn::kul::dao::names<plamn::input::coupling::Momentum>
{
    static constexpr std::string_view of[] = {"with_pe", "without_pe"};
};
template<>
struct mkn::kul::dao::names<plamn::input::coupling::Energy>
{
    static constexpr std::string_view of[] = {"none", "poynting_enthalpy"};
};
template<>
struct mkn::kul::dao::names<plamn::input::coupling::Timing>
{
    static constexpr std::string_view of[] = {"end_of_substep", "substep_average"};
};


namespace plamn::input
{

// one context's pieces: none fed back by default
struct Coupling
{
    using Feedback = coupling::Feedback;
    using Area     = coupling::Area;
    using Reflux   = coupling::Reflux;
    using Pressure = coupling::Pressure;
    using MassFlux = coupling::MassFlux;
    using Momentum = coupling::Momentum;
    using Energy   = coupling::Energy;
    using Timing   = coupling::Timing;

    Feedback feedback      = Feedback::none;
    Area area              = Area::boundary;
    std::size_t band_cells = 1; // Area::band's width, coarse cells
    Reflux reflux          = Reflux::redo_step;
    Pressure pressure      = Pressure::trace;
    MassFlux mass          = MassFlux::moments;
    Momentum momentum      = Momentum::with_pe;
    Energy energy          = Energy::poynting_enthalpy;
    Timing timing          = Timing::end_of_substep;

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"feedback", self.feedback},     dao::kv{"area", self.area},
                          dao::kv{"band_cells", self.band_cells}, dao::kv{"reflux", self.reflux},
                          dao::kv{"pressure", self.pressure},     dao::kv{"mass", self.mass},
                          dao::kv{"momentum", self.momentum},     dao::kv{"energy", self.energy},
                          dao::kv{"timing", self.timing}};
    }
};

constexpr bool syncs(Coupling const& c)
{
    return c.feedback == Coupling::Feedback::sync
           or c.feedback == Coupling::Feedback::sync_and_reflux;
}
constexpr bool refluxes(Coupling const& c)
{
    return c.feedback == Coupling::Feedback::reflux
           or c.feedback == Coupling::Feedback::sync_and_reflux;
}

// band_cells at least 1; the pieces not implemented yet refused (#238)
void check(Coupling const& c);

inline void check(Coupling const& c)
{
    if (c.band_cells < 1)
        detail::fail("coupling: band_cells at least 1");
    if (c.area == Coupling::Area::band) // nothing reads band_cells yet
        detail::fail("coupling: area band, not yet (#238)");
    if (refluxes(c))
    {
        auto const no = [](std::string const& what) {
            detail::fail("coupling reflux: no " + what + " yet (#238)");
        };
        if (c.reflux != Coupling::Reflux::redo_step)
            no("band_correction");
        if (c.mass != Coupling::MassFlux::moments)
            no("particle_crossings");
        if (c.timing != Coupling::Timing::end_of_substep)
            no("substep_average");
    }
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_COUPLING_HPP */
