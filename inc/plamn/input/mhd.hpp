#ifndef PLAMN_INPUT_MHD_HPP
#define PLAMN_INPUT_MHD_HPP

#include "plamn/core/models/options/mhd_options_def.hpp"

#include "plamn/input/def.hpp"
#include "plamn/input/ohm.hpp"

#include "mkn/kul/dao.hpp"

#include <cmath>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao


// the MHD choices by their C++ names (plamn.etc's): index i names the value i, MHDOff (0) included
//  as the build's "no MHD", refused as an input's choice
template<>
struct mkn::kul::dao::names<plamn::MHDOpts::TimeIntegratorType>
{
    static constexpr std::string_view of[] = {"MHDOff", "Euler", "TVDRK2", "TVDRK3", "SSPRK4_5"};
};

template<>
struct mkn::kul::dao::names<plamn::MHDOpts::ReconstructionType>
{
    static constexpr std::string_view of[]
        = {"MHDOff", "Constant", "Linear", "WENO3", "WENOZ", "MP5"};
};

template<>
struct mkn::kul::dao::names<plamn::MHDOpts::SlopeLimiterType>
{
    static constexpr std::string_view of[] = {"MHDOff", "None", "VanLeer", "MinMod"};
};

template<>
struct mkn::kul::dao::names<plamn::MHDOpts::RiemannSolverType>
{
    static constexpr std::string_view of[] = {"MHDOff", "Rusanov", "HLL", "HLLD"};
};


// the MHD model's input (doc/input.md): its scheme, dissipation and Hall term
namespace plamn::input
{

// the finite volume method, a build's (compiled in, mkn.py's --reconstruction, --limiter,
//  --riemann): none, the build's; given, it must be the build's (solver/mhd/model.hpp)
struct FvMethod
{
    std::optional<MHDOpts::ReconstructionType> reconstruction{};
    std::optional<MHDOpts::SlopeLimiterType> limiter{};
    std::optional<MHDOpts::RiemannSolverType> riemann{};

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"reconstruction", self.reconstruction},
                          dao::kv{"limiter", self.limiter}, dao::kv{"riemann", self.riemann}};
    }
};

// gamma: the adiabatic index; time_integrator: required (MHDOff refused); hyper resistivity
//  needs the Hall term
struct Mhd
{
    using TimeIntegrator = MHDOpts::TimeIntegratorType;

    double gamma                   = 5. / 3.;
    TimeIntegrator time_integrator = TimeIntegrator::MHDOff;
    FvMethod fv_method{};
    double resistivity        = 0;
    double hyper_resistivity  = 0;
    Ohm::HyperMode hyper_mode = Ohm::HyperMode::constant;
    bool hall                 = false;

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"gamma", self.gamma},
                          dao::kv{"time_integrator", self.time_integrator, dao::required},
                          dao::kv{"fv_method", self.fv_method},
                          dao::kv{"resistivity", self.resistivity},
                          dao::kv{"hyper_resistivity", self.hyper_resistivity},
                          dao::kv{"hyper_mode", self.hyper_mode},
                          dao::kv{"hall", self.hall}};
    }
};

void check(Mhd const& mhd);

inline void check(Mhd const& mhd)
{
    using I = Mhd::TimeIntegrator;
    if (mhd.time_integrator == I::MHDOff or mhd.time_integrator >= I::count)
        detail::fail("mhd: a time integrator (Euler, TVDRK2, TVDRK3 or SSPRK4_5)");
    if (!std::isfinite(mhd.gamma) or !(mhd.gamma > 1)) // NaN and inf refused
        detail::fail("mhd: gamma must be finite and > 1");
    if (!std::isfinite(mhd.resistivity) or !std::isfinite(mhd.hyper_resistivity)
        or mhd.resistivity < 0 or mhd.hyper_resistivity < 0)
        detail::fail("mhd: resistivities must be finite and >= 0");
    if (mhd.hyper_mode >= Ohm::HyperMode::count)
        detail::fail("mhd: hyper_mode constant or spatial");
    if (mhd.hyper_resistivity > 0 and not mhd.hall)
        detail::fail("mhd: hyper resistivity (nu > 0) needs the Hall term");
    // a given choice is named (the build check names it): not MHDOff, below count
    auto const unnamed = [](auto const& choice) {
        using E = std::remove_cvref_t<decltype(*choice)>;
        return choice and (*choice == E::MHDOff or *choice >= E::count);
    };
    if (unnamed(mhd.fv_method.reconstruction) or unnamed(mhd.fv_method.limiter)
        or unnamed(mhd.fv_method.riemann))
        detail::fail("mhd: fv_method's choices are one of their names, not MHDOff");
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_MHD_HPP */
