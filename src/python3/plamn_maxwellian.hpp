#ifndef PLAMN_PYTHON3_PLAMN_MAXWELLIAN_HPP
#define PLAMN_PYTHON3_PLAMN_MAXWELLIAN_HPP

// a Maxwellian load's profiles and spec (plamn_etc: one type for every simulator module, whose
//  MaxwellianInitializer takes them): doc/src/python3/particles.md

#include "plamn/core/data/ions/particle_initializers/maxwellian_spec.hpp"
#include "plamn_dict.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <string>

namespace plamn::python3
{
inline void declare_maxwellian(nb::module_& m)
{
    using core::Basis;
    using core::MaxwellianDraws;
    using core::MaxwellianProfiles;
    using core::MaxwellianSpec;
    using Functions = std::array<nb::callable, 3>;

    nb::enum_<Basis>(m, "Basis")
        .value("cartesian", Basis::Cartesian)
        .value("magnetic", Basis::Magnetic);
    nb::enum_<MaxwellianDraws>(m, "MaxwellianDraws")
        .value("stream", MaxwellianDraws::stream)
        .value("counter", MaxwellianDraws::counter);

    // python callables f(x[, y[, z]]), as a simulation's input takes them
    auto const functions = [](Functions const& fns) {
        std::array<MaxwellianProfiles::Function, 3> out;
        for (std::size_t i = 0; i < 3; ++i)
            out[i] = init_function(fns[i]);
        return out;
    };
    nb::class_<MaxwellianProfiles>(m, "MaxwellianProfiles")
        .def(
            "__init__",
            [=](MaxwellianProfiles* self, nb::callable const& density, Functions const& bulk,
                Functions const& thermal, std::optional<Functions> const& magnetic) {
                new (self) MaxwellianProfiles{
                    .density         = init_function(density),
                    .bulkVelocity    = functions(bulk),
                    .thermalVelocity = functions(thermal),
                    .magneticField   = magnetic ? functions(*magnetic)
                                                : std::array<MaxwellianProfiles::Function, 3>{}};
            },
            nb::arg("density"), nb::arg("bulk_velocity"), nb::arg("thermal_velocity"),
            nb::arg("magnetic_field") = nb::none());

    MaxwellianSpec const defaults{.nppc = 0};
    nb::class_<MaxwellianSpec>(m, "MaxwellianSpec")
        .def(
            "__init__",
            [](MaxwellianSpec* self, std::uint32_t const nppc,
               std::optional<std::size_t> const seed, Basis const basis,
               double const density_cut_off, double const density_background,
               std::string const& population_name, std::optional<double> const over_alloc,
               MaxwellianDraws const draws) {
                new (self) MaxwellianSpec{.nppc              = nppc,
                                          .seed              = seed,
                                          .basis             = basis,
                                          .densityCutOff     = density_cut_off,
                                          .densityBackground = density_background,
                                          .populationName    = population_name,
                                          .overAlloc         = over_alloc,
                                          .draws             = draws};
            },
            nb::arg("nppc"), nb::kw_only(), nb::arg("seed") = nb::none(),
            nb::arg("basis") = defaults.basis, nb::arg("density_cut_off") = defaults.densityCutOff,
            nb::arg("density_background") = defaults.densityBackground,
            nb::arg("population_name")    = defaults.populationName,
            nb::arg("over_alloc") = nb::none(), nb::arg("draws") = defaults.draws)
        .def_rw("nppc", &MaxwellianSpec::nppc)
        .def_rw("seed", &MaxwellianSpec::seed)
        .def_rw("basis", &MaxwellianSpec::basis)
        .def_rw("density_cut_off", &MaxwellianSpec::densityCutOff)
        .def_rw("density_background", &MaxwellianSpec::densityBackground)
        .def_rw("population_name", &MaxwellianSpec::populationName)
        .def_rw("over_alloc", &MaxwellianSpec::overAlloc)
        .def_rw("draws", &MaxwellianSpec::draws);
}
} // namespace plamn::python3

#endif // PLAMN_PYTHON3_PLAMN_MAXWELLIAN_HPP
