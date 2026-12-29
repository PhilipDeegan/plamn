#ifndef PLAMN_PYTHON3_PLAMN_PARTICLES_HPP
#define PLAMN_PYTHON3_PLAMN_PARTICLES_HPP

// a simulator module's particles without a simulation: a patch's layout, its domain particle
//  array, and a Maxwellian load into it (the simulation's own: the same seed, the same particles
//  in the same cells): doc/src/python3/particles.md

#include "plamn/core/data/ions/particle_initializers/maxwellian_particle_initializer.hpp"
#include "plamn/core/data/ions/particle_initializers/maxwellian_spec.hpp"
#include "plamn/core/data/particles/appending/column_appending.hpp"
#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn_layout.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>

#include <array>
#include <cstddef>
#include <new>
#include <span>

namespace nb = nanobind;

namespace plamn::python3
{
// after declare_data_wrangler: its ParticleArray is the array returned here
template<typename Patch_t>
void declare_particles(nb::module_& m)
{
    using Layout_t     = Patch_t::Layout_t;
    using PyLayout_t   = PyLayout<Layout_t>;
    using Particles_t  = Patch_t::Particles_t;
    using Initializer  = core::MaxwellianParticleInitializer<Particles_t, Layout_t>;
    auto constexpr dim = Layout_t::dimension;
    using Ints         = std::array<int, dim>;
    using Doubles      = std::array<double, dim>;

    // made here: no tiling or clusters (damn's default tiling); a simulator's (getLayouts): its
    nb::class_<PyLayout_t>(m, "PatchLayout")
        .def(
            "__init__",
            [](PyLayout_t* self, Ints const& lower, Ints const& upper, Doubles const& dx,
               Doubles const& origin, int const level) {
                new (self) PyLayout_t{Layout_t{{lower, upper}, dx, origin, level}};
            },
            nb::arg("lower"), nb::arg("upper"), nb::arg("dx"), nb::arg("origin"),
            nb::arg("level") = 0)
        .def_prop_ro("lower", [](PyLayout_t const& l) { return Ints(l->cells.lower); })
        .def_prop_ro("upper", [](PyLayout_t const& l) { return Ints(l->cells.upper); })
        .def_prop_ro("dx", [](PyLayout_t const& l) { return l->dx; })
        .def_prop_ro("origin", [](PyLayout_t const& l) { return Doubles(l->origin); })
        .def_prop_ro("level", [](PyLayout_t const& l) { return l->level; });

    // a patch's domain array, as the simulation makes it (its chunks' gaps included)
    m.def("make_particles", [](PyLayout_t const& layout) {
        return Patch_t::make_particles(*layout, core::ParticleArray::domain);
    });

    // a new domain array holding the particles of these columns (C contiguous, one row a particle:
    //  weight (n), iCell (n, dim), delta (n, dim), v (n, 3)), all in the layout's cells
    using Doubles_in = nb::ndarray<double const, nb::c_contig, nb::device::cpu>;
    using Ints_in    = nb::ndarray<int const, nb::c_contig, nb::device::cpu>;
    m.def(
        "particles_from_arrays",
        [](PyLayout_t const& layout, Doubles_in const& weight, Ints_in const& iCell,
           Doubles_in const& delta, Doubles_in const& v) {
            auto const span = [](auto const& a) { return std::span{a.data(), a.size()}; };
            auto particles  = Patch_t::make_particles(*layout, core::ParticleArray::domain);
            core::append_columns<core::ParticleType::Domain>(
                particles, layout->cells,
                core::ParticleColumns<dim>{span(weight), span(iCell), span(delta), span(v)},
                core::over_alloc_fraction<Particles_t::layout_mode>());
            return particles;
        },
        nb::arg("layout"), nb::arg("weight"), nb::arg("iCell"), nb::arg("delta"), nb::arg("v"));

    nb::class_<Initializer>(m, "MaxwellianInitializer")
        .def(nb::init<core::MaxwellianProfiles const&, core::MaxwellianSpec const&>(),
             nb::arg("profiles"), nb::arg("spec"))
        .def(
            "load",
            [](Initializer const& init, Particles_t& particles, PyLayout_t const& layout) {
                init.loadParticles(particles, *layout);
            },
            nb::arg("particles"), nb::arg("layout"))
        .def(
            "nbr_particles",
            [](Initializer const& init, PyLayout_t const& layout) {
                return init.nbrParticles(*layout);
            },
            nb::arg("layout"));
}
} // namespace plamn::python3

#endif // PLAMN_PYTHON3_PLAMN_PARTICLES_HPP
