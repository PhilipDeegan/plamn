#ifndef PLAMN_SIMULATOR_SIMULATOR_ACCESS_HPP
#define PLAMN_SIMULATOR_SIMULATOR_ACCESS_HPP

// plamn::Simulator: what tests and diagnostics read: domain values, particle counts, summary
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn/core/data/particles/particles_memory.hpp"
#include "plamn/core/models/quantities/quantity.hpp"
#include "plamn/core/numerics/boundary_condition/field_boundary_condition.hpp"

#include "plamn/amr/leases.hpp"
#include "plamn/amr/untiled.hpp"

#include "plamn/solver/hybrid/model.hpp"

#include "plamn/simulator/simulator.hpp" // IWYU pragma: keep (the class)

#include "damn/amr/box_data.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/level_field.hpp"
#include "damn/comm/comm.hpp"
#include "damn/comm/def.hpp"
#include "damn/comm/gather.hpp"
#include "damn/comm/reduce.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/mpi/scope_timing.hpp"

#include "mkn/kul/mem.hpp"

#if DAMN_HAVE_MKN_GPU_HW
#include "mkn/gpu/smi.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <iterator>
#include <numeric>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

namespace plamn
{
template<auto opts>
auto Simulator<opts>::memory() -> std::vector<MemoryRow>
{
    std::vector<MemoryRow> rows;
    for (std::size_t ln = 0; ln < n_levels(); ++ln)
        models_.visit(ln, [&](auto& model) {
            auto const level   = "hier/level" + std::to_string(ln);
            std::size_t fields = 0, used = 0, allocated = 0;
            std::array<core::ArrayMemory, core::particle_array_kinds> arrays{};
            std::set<void const*> seen; // a level's sets, and those of patches made apart
            for (auto const& patch : model.levels[static_cast<int>(ln)].data)
            {
                auto const& sets = patch->binding_.sets;
                if (!sets or !seen.insert(sets.get()).second)
                    continue;
                auto const& specs = sets->specs();
                for (std::size_t s = 0; s < specs.size(); ++s)
                {
                    fields += specs[s].fields.size();
                    for (auto const& field : specs[s].fields) // at its centering, patches only
                        for (std::size_t slot = 0; slot < sets->slots(); ++slot)
                            if (sets->used(slot))
                                used += sets->values(field.name, slot) * sizeof(double);
                    allocated += std::as_const(*sets).arena(s).bytes();
                }
                if constexpr (std::remove_cvref_t<decltype(*sets)>::has_particles)
                    sets->particles().for_each([&](auto const array, auto const& particles) {
                        arrays[static_cast<std::size_t>(array)] += core::particle_memory(particles);
                    });
            }
            rows.emplace_back(level + "/fields", fields, used, allocated);
            for (std::size_t a = 0; a < arrays.size(); ++a)
                if (arrays[a].allocated)
                    rows.emplace_back(level + "/particles/" + core::particle_array_names[a],
                                      arrays[a].particles, arrays[a].used, arrays[a].allocated);
        });
    for (auto const& [bytes, name] :
         {std::pair{damn::AllocatedBytes<damn::Allocators::cpu>::get(), "cpu"},
          std::pair{damn::AllocatedBytes<damn::Allocators::aligned>::get(), "aligned"},
          std::pair{damn::AllocatedBytes<damn::Allocators::device>::get(), "device"}})
        if (bytes)
            rows.emplace_back(std::string{"allocated/"} + name, 0, bytes, bytes);
    // measured, to check the counts by: the process's resident memory, the device's in use (every
    //  process's, the context's too) of its total
    auto const rss = mkn::kul::mem::rss_bytes();
    rows.emplace_back("measured/rss", 0, rss, rss);
#if DAMN_HAVE_MKN_GPU_HW
    if (auto const device = mkn::gpu::memory())
        rows.emplace_back("measured/device", 0, device->used(), device->total);
#endif
    return rows;
}

template<auto opts>
std::vector<double> Simulator<opts>::domain_values(std::string const& name, std::size_t const ln)
{
    std::vector<double> values;
    models_.visit(ln, [&](auto& model) {
        auto& ld = model.levels[static_cast<int>(ln)];
        amr::Leases leases; // tiled fields: read on untiled temporaries
        leases.add(ld, {name}, amr::Lease::read);
        for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
        {
            auto const& cells = ld.patches[i].box;
            bool const found  = damn::amr::with_resource(ld.data[i], name, [&](auto& r) {
                if constexpr (damn::amr::BoxData<std::decay_t<decltype(r)>, dimension>)
                    damn::core::for_each_point(domain_box(r, cells), [&](auto const& p) {
                        values.push_back(value(r, cells, p));
                    });
            });
            if (!found)
                throw std::runtime_error("plamn Simulator: no resource " + name);
        }
    });
    return values;
}

template<auto opts>
std::vector<double> Simulator<opts>::all_domain_values(std::string const& name,
                                                       std::size_t const ln)
{
    auto const mine = domain_values(name, ln);
    if (hierarchy_.n_ranks == 1)
        return mine;

    // every rank's values and per patch sizes (a rank may have no patch)
    std::vector<int> sizes; // of my patches, in my level order
    models_.visit(ln, [&](auto& model) {
        auto& ld = model.levels[static_cast<int>(ln)];
        amr::Leases leases; // tiled fields: read on untiled temporaries
        leases.add(ld, {name}, amr::Lease::read);
        for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
            damn::amr::with_resource(ld.data[i], name, [&](auto& r) {
                if constexpr (damn::amr::BoxData<std::decay_t<decltype(r)>, dimension>)
                    sizes.push_back(static_cast<int>(domain_box(r, ld.patches[i].box).size()));
            });
    });

    // every rank's values, and where each rank's start
    auto const gather = [&]<typename T>(std::vector<T> const& v) {
        auto const counts = damn::comm::all_gather(static_cast<int>(v.size()));
        std::vector<int> displs(counts.size());
        std::exclusive_scan(counts.begin(), counts.end(), displs.begin(), 0);
        return std::make_pair(damn::comm::all_gather_flat(std::span<T const>{v}), displs);
    };
    auto const [values, value_at]   = gather(mine);
    auto const [all_sizes, size_at] = gather(sizes);

    // a rank's patches come in level order: walk the level, taking each patch's values from its
    //  rank's next ones
    std::vector<std::size_t> next_value(hierarchy_.n_ranks), next_size(hierarchy_.n_ranks);
    for (int r = 0; r < hierarchy_.n_ranks; ++r)
    {
        next_value[r] = static_cast<std::size_t>(value_at[r]);
        next_size[r]  = static_cast<std::size_t>(size_at[r]);
    }
    std::vector<double> ordered;
    ordered.reserve(values.size());
    for (auto const& patch : hierarchy_.boxes.levels[ln].patches)
    {
        auto const size = static_cast<std::size_t>(all_sizes[next_size[patch.rank]++]);
        auto const from = values.begin() + static_cast<std::ptrdiff_t>(next_value[patch.rank]);
        ordered.insert(ordered.end(), from, from + static_cast<std::ptrdiff_t>(size));
        next_value[patch.rank] += size;
    }
    return ordered;
}

template<auto opts>
std::vector<double> Simulator<opts>::level_values(std::string const& name, std::size_t const ln)
{
    // one per point, in point order: the same for any decomposition (the boxes' order is not)
    auto const field = level_field(name, ln);
    std::vector<std::pair<std::array<int, dimension>, double>> rows;
    rows.reserve(field.values.size());
    std::size_t k = 0;
    for (auto const& box : field.boxes)
        damn::core::for_each_point(
            box, [&](auto const& p) { rows.emplace_back(p.toArray(), field.values[k++]); });
    std::ranges::sort(rows);
    std::vector<double> values(rows.size());
    std::ranges::transform(rows, values.begin(), [](auto const& row) { return row.second; });
    return values;
}

template<auto opts>
typename Simulator<opts>::LevelField Simulator<opts>::level_field(std::string const& name,
                                                                  std::size_t const ln)
{
    damn::amr::LevelFieldBuilder<dimension> builder;
    models_.visit(ln, [&](auto& model) {
        auto& ld = model.levels[static_cast<int>(ln)];
        amr::Leases leases; // tiled fields: read on untiled temporaries
        leases.add(ld, {name}, amr::Lease::read);
        for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
        {
            auto const& cells = ld.patches[i].box;
            bool const found  = damn::amr::with_resource(ld.data[i], name, [&](auto& r) {
                if constexpr (damn::amr::BoxData<std::decay_t<decltype(r)>, dimension>)
                {
                    auto const centering = core::centering<dimension>(*r.field);
                    for (std::size_t d = 0; d < dimension; ++d)
                        builder.dual(d, centering[d] == core::Centering::dual);
                    builder.add(domain_box(r, cells),
                                [&](auto const& p) { return value(r, cells, p); });
                }
            });
            if (!found)
                throw std::runtime_error("plamn Simulator: no resource " + name);
        }
    });
    if (hierarchy_.n_ranks > 1) // without MPI (one rank): no communicator to ask
        builder.gather();
    return builder.build();
}

template<auto opts>
Simulator<opts>::~Simulator()
{
    if (!timing_)
        return;
    if (!damn::comm::initialized() or damn::comm::finalized())
        return;         // too late to write
    std::error_code ec; // pyphare makes it on rank 0, maybe not yet
    std::filesystem::create_directories(std::filesystem::path{timings_prefix}.parent_path(), ec);
    damn::mpi::stop_scope_timing();
}

template<auto opts>
std::string Simulator<opts>::summary()
{
    using Patch_t     = solver::HybridModel<opts>::Patch_t;
    auto constexpr gw = Patch_t::field_ghost_width;

    std::stringstream ss;
    std::uint64_t total = 0;
    for (std::size_t ln = 0; ln < hierarchy_.levels.size(); ++ln)
    {
        auto& l  = hierarchy_.levels[ln];
        auto& ld = data_(ln);
        // patches, cells, patch ghost cells, level ghost cells, particles
        std::array<std::uint64_t, 5> mine{}, all{};
        for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
        {
            auto const& box   = ld.patches[i].box;
            auto const& links = l.links.neighbours.of[i];
            ++mine[0];
            mine[1] += static_cast<std::uint64_t>(box.size());
            damn::core::for_each_point(damn::core::grow(box, gw), [&](auto const& p) {
                if (damn::core::isIn(p, box))
                    return;
                bool const neighbour = std::any_of(links.begin(), links.end(), [&](auto const& k) {
                    return damn::core::isIn(p, damn::core::shift(k.patch.box, k.shift));
                });
                ++mine[neighbour ? 2 : 3];
            });
        }
        mine[4] = particle_count(ln);

        all = mine;
        if (hierarchy_.n_ranks > 1) // the sum on rank 0, none elsewhere
        {
            auto const sum = damn::comm::reduce_to(0, std::span<std::uint64_t const>{mine},
                                                   damn::comm::Op::sum);
            std::copy(sum.begin(), sum.end(), all.begin());
        }
        ss << "lvl:" << ln << " (" << all[0] << "," << all[1] << "," << all[2] << "," << all[3]
           << ") parts(" << all[4] << "), \n";
        total += all[4];
    }
    if (hierarchy_.rank != 0)
        return "";
    ss << "tot:" << total;
    return ss.str();
}

template<auto opts>
std::string Simulator<opts>::to_str() const
{
    std::stringstream ss;
    ss << "PLAMN SIMULATOR\n";
    ss << "------------------------------------\n";
    ss << "interpolation order  : " << interp_order << "\n";
    ss << "dimension            : " << dimension << "\n";
    ss << "time step            : " << stepper_.time().dt << "\n";
    ss << "number of time steps : " << stepper_.spec().step_count << "\n";
    ss << "levels               : " << hierarchy_.levels.size() << "\n";
    return ss.str();
}

} // namespace plamn

#endif // PLAMN_SIMULATOR_SIMULATOR_ACCESS_HPP
