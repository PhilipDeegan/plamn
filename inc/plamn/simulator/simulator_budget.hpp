#ifndef PLAMN_SIMULATOR_SIMULATOR_BUDGET_HPP
#define PLAMN_SIMULATOR_SIMULATOR_BUDGET_HPP

// plamn::Simulator: conserved totals over the composite hierarchy (each level's cells the next
//  level does not cover), the measure of a model boundary's feedback: #238
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

#include "plamn/core/data/electrons/closures.hpp"
#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particle_iteration.hpp"
#include "plamn/core/models/quantities/quantity.hpp"

#include "plamn/simulator/coupling.hpp"
#include "plamn/simulator/simulator.hpp" // IWYU pragma: keep (the class)

#include "damn/amr/box_data.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/leases.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/untiled.hpp"
#include "damn/comm/def.hpp"
#include "damn/comm/reduce.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/centering.hpp"

#include "mkn/kul/std/array.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace plamn
{
template<auto opts>
std::vector<std::array<double, 5>> Simulator<opts>::composite_totals()
{
    std::vector<std::array<double, 5>> out(hierarchy_.levels.size());
    for (std::size_t ln = 0; ln < hierarchy_.levels.size(); ++ln)
    {
        std::vector<Box_t> covered;
        if (ln + 1 < hierarchy_.levels.size())
            for (auto const& patch : hierarchy_.boxes.levels[ln + 1].patches)
                covered.push_back(damn::core::coarsen(patch.box, hierarchy_.boxes.ratio));
        auto const uncovered = [&](auto const& p) {
            return std::none_of(covered.begin(), covered.end(),
                                [&](auto const& b) { return damn::core::isIn(p, b); });
        };
        auto const dx = damn::amr::mesh_size(hierarchy_.boxes, static_cast<int>(ln));
        double dV     = 1;
        for (auto const d : dx)
            dV *= d;
        models_.visit(ln, [&](auto& model) {
            composite_totals_(model.levels[static_cast<int>(ln)], uncovered, dV, out[ln]);
        });
    }
    if (hierarchy_.n_ranks > 1 and !out.empty()) // no levels yet: nothing to reduce
        damn::comm::all_reduce(std::span{out.data()->data(), out.size() * 5}, damn::comm::Op::sum);
    return out;
}

template<auto opts>
double Simulator<opts>::field_total_(auto& ld, std::string const& name, auto const& uncovered,
                                     auto&& of)
{
    damn::amr::Leases leases; // tiled fields: read on untiled temporaries
    leases.add(ld, {name}, damn::amr::Lease::read);
    double sum = 0;
    for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
    {
        auto const& cells = ld.patches[i].box;
        damn::amr::with_resource(ld.data[i], name, [&](auto& r) {
            if constexpr (damn::amr::BoxData<std::decay_t<decltype(r)>, dimension>)
                damn::core::for_each_point(cells, [&](auto const& p) { // a point per cell
                    if (uncovered(p))
                        sum += of(value(r, cells, p));
                });
        });
    }
    return sum;
}

// MHD: its conserved state
template<auto opts>
void Simulator<opts>::composite_totals_(auto& ld, auto const& uncovered, double const dV,
                                        std::array<double, 5>& totals)
    requires(!requires { ld.data[0]->ions; })
{
    auto const self = [](double const v) { return v; };
    totals[0] += dV * field_total_(ld, "rho", uncovered, self);
    for (std::size_t c = 0; c < 3; ++c)
        totals[1 + c] += dV * field_total_(ld, std::string{"rhoV_"} + "xyz"[c], uncovered, self);
    totals[4] += dV * field_total_(ld, "Etot", uncovered, self);
}

// hybrid: the ions' particles, B^2 / 2, and (over MHD) the isothermal electrons' Pe / (gamma - 1)
//  MHD's Etot carries. Fully kinetic: every species' particles, B^2 / 2 and E^2 / (2 c^2)
template<auto opts>
void Simulator<opts>::composite_totals_(auto& ld, auto const& uncovered, double const dV,
                                        std::array<double, 5>& totals)
    requires(requires { ld.data[0]->ions; })
{
    double electrons           = 0; // n_e: sum of charge weights
    auto const each_population = [](auto& patch, auto&& fn) {
        if constexpr (requires { patch.for_each_species(fn); })
            patch.for_each_species([&](auto& species) {
                for (auto& pop : species.populations)
                    fn(pop);
            });
        else
            for (auto& pop : patch.ions)
                fn(pop);
    };
    for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
        each_population(*ld.data[i], [&](auto& pop) {
            double const m = pop.mass(), q = pop.charge();
            core::for_each_particle(pop.domainParticles(), [&](auto const& p) {
                if (p.weight() == 0 or !uncovered(core::cellAsPoint(p)))
                    return;
                double const w = p.weight() * dV;
                auto const& v  = p.v();
                totals[0] += w * m;
                for (std::size_t c = 0; c < 3; ++c)
                    totals[1 + c] += w * m * v[c];
                totals[4] += w * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) / 2;
                electrons += w * q;
            });
        });
    // B^2 / 2 of the cell centred B, as MHD's Etot and the sync have it (faces meaned): by
    //  resource, tiled fields' too. Fully kinetic: E^2 / (2 c^2) too, as cell centred
    auto const cell = mkn::kul::ConstArray<core::Centering, dimension>(core::Centering::dual);
    bool constexpr fully_kinetic   = requires { ld.data[0]->for_each_species([](auto&) {}); };
    std::size_t constexpr n_fields = fully_kinetic ? 6 : 3;
    double c2                      = 1;
    if constexpr (fully_kinetic)
        c2 = models_.fk.input.c_over_va * models_.fk.input.c_over_va;
    for (std::size_t f = 0; f < n_fields; ++f)
    {
        auto const c           = f % 3;
        double const weight    = f < 3 ? 1. : 1. / c2;
        std::string const name = std::string{f < 3 ? "EM_B_" : "EM_E_"} + "xyz"[c];
        damn::amr::Leases leases; // tiled fields: read on untiled temporaries
        leases.add(ld, {name}, damn::amr::Lease::read);
        for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
        {
            auto const& cells = ld.patches[i].box;
            damn::amr::with_resource(ld.data[i], name, [&](auto& r) {
                if constexpr (damn::amr::BoxData<std::decay_t<decltype(r)>, dimension>)
                {
                    auto const from = damn::core::centering<dimension>(*r.field);
                    damn::core::for_each_point(cells, [&](auto const& p) {
                        if (!uncovered(p))
                            return;
                        double const b = simulator::coupling::stencil_mean(
                            from, cell, p, [&](auto const& q) { return value(r, cells, q); });
                        totals[4] += weight * dV * b * b / 2;
                    });
                }
            });
        }
    }
    if constexpr (Models_t::hybrid_on and Models_t::mhd_on)
        if (models_.has_mhd_levels())
            totals[4] += electrons * core::hybrid::coupling_Te(*models_.hybrid.electron_closure)
                         / (models_.mhd.gamma - 1);
}

} // namespace plamn

#endif // PLAMN_SIMULATOR_SIMULATOR_BUDGET_HPP
