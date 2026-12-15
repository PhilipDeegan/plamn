#ifndef PLAMN_SIMULATOR_SIMULATOR_ACCESS_HPP
#define PLAMN_SIMULATOR_SIMULATOR_ACCESS_HPP

// plamn::Simulator: what tests and diagnostics read: domain values, particle counts, summary
// IWYU pragma: private, include "plamn/simulator/simulator.hpp"

#include "plamn/core/data/particles/level_particles.hpp"
#include "plamn/core/data/particles/particles_memory.hpp"
#include "plamn/core/models/quantities/quantity.hpp"

#include "plamn/amr/untiled.hpp"

#include "plamn/solver/hybrid/model.hpp"

#include "plamn/simulator/simulator.hpp" // IWYU pragma: keep (the class)

#include "damn/amr/box_data.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/mpi/scope_timing.hpp"

#include "mkn/kul/mem.hpp"

#if DAMN_HAVE_MKN_GPU_HW
#include "mkn/gpu/smi.hpp"
#endif

#include "mpi.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <map>
#include <numeric>
#include <set>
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
        Leases leases; // tiled fields: read on untiled temporaries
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
    if (n_ranks_ == 1)
        return mine;

    // every rank's values and per patch sizes (a rank may have no patch)
    std::vector<int> sizes; // of my patches, in my level order
    models_.visit(ln, [&](auto& model) {
        auto& ld = model.levels[static_cast<int>(ln)];
        Leases leases; // tiled fields: read on untiled temporaries
        leases.add(ld, {name}, amr::Lease::read);
        for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
            damn::amr::with_resource(ld.data[i], name, [&](auto& r) {
                if constexpr (damn::amr::BoxData<std::decay_t<decltype(r)>, dimension>)
                    sizes.push_back(static_cast<int>(domain_box(r, ld.patches[i].box).size()));
            });
    });

    auto const gather = [&]<typename T>(std::vector<T> const& v, MPI_Datatype const type) {
        int const n = static_cast<int>(v.size());
        std::vector<int> counts(n_ranks_), displs(n_ranks_);
        MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
        std::partial_sum(counts.begin(), counts.end() - 1, displs.begin() + 1);
        std::vector<T> all(static_cast<std::size_t>(displs.back() + counts.back()));
        MPI_Allgatherv(v.data(), n, type, all.data(), counts.data(), displs.data(), type,
                       MPI_COMM_WORLD);
        return std::make_pair(all, displs);
    };
    auto const [values, value_at]   = gather(mine, MPI_DOUBLE);
    auto const [all_sizes, size_at] = gather(sizes, MPI_INT);

    // a rank's patches come in level order: walk the level, taking each patch's values from its
    //  rank's next ones
    std::vector<std::size_t> next_value(n_ranks_), next_size(n_ranks_);
    for (int r = 0; r < n_ranks_; ++r)
    {
        next_value[r] = static_cast<std::size_t>(value_at[r]);
        next_size[r]  = static_cast<std::size_t>(size_at[r]);
    }
    std::vector<double> ordered;
    ordered.reserve(values.size());
    for (auto const& patch : hierarchy_.levels[ln].patches)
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
    return level_field(name, ln).values;
}

template<auto opts>
typename Simulator<opts>::LevelField Simulator<opts>::level_field(std::string const& name,
                                                                  std::size_t const ln)
{
    std::vector<int> points; // dimension per point
    std::vector<double> values;
    std::array<int, dimension> dual{}; // 1: dual along that direction (0 on a rank without patch)
    models_.visit(ln, [&](auto& model) {
        auto& ld = model.levels[static_cast<int>(ln)];
        Leases leases; // tiled fields: read on untiled temporaries
        leases.add(ld, {name}, amr::Lease::read);
        for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
        {
            auto const& cells = ld.patches[i].box;
            bool const found  = damn::amr::with_resource(ld.data[i], name, [&](auto& r) {
                if constexpr (damn::amr::BoxData<std::decay_t<decltype(r)>, dimension>)
                {
                    auto const centering = core::centering<dimension>(*r.field);
                    for (std::size_t d = 0; d < dimension; ++d)
                        dual[d] = centering[d] == core::QtyCentering::dual;
                    damn::core::for_each_point(domain_box(r, cells), [&](auto const& p) {
                        for (std::size_t d = 0; d < dimension; ++d)
                            points.push_back(p[d]);
                        values.push_back(value(r, cells, p));
                    });
                }
            });
            if (!found)
                throw std::runtime_error("plamn Simulator: no resource " + name);
        }
    });
    if (n_ranks_ > 1)
    {
        MPI_Allreduce(MPI_IN_PLACE, dual.data(), static_cast<int>(dimension), MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
        auto const gather = [&]<typename T>(std::vector<T> const& v, MPI_Datatype const type) {
            int const n = static_cast<int>(v.size());
            std::vector<int> counts(n_ranks_), displs(n_ranks_);
            MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
            std::partial_sum(counts.begin(), counts.end() - 1, displs.begin() + 1);
            std::vector<T> all(static_cast<std::size_t>(displs.back() + counts.back()));
            MPI_Allgatherv(v.data(), n, type, all.data(), counts.data(), displs.data(), type,
                           MPI_COMM_WORLD);
            return all;
        };
        points = gather(points, MPI_INT);
        values = gather(values, MPI_DOUBLE);
    }

    std::map<std::array<int, dimension>, double> by_point;
    for (std::size_t k = 0; k < values.size(); ++k)
    {
        std::array<int, dimension> p{};
        for (std::size_t d = 0; d < dimension; ++d)
            p[d] = points[k * dimension + d];
        by_point.emplace(p, values[k]); // the first patch's
    }
    LevelField out;
    out.values.reserve(by_point.size());
    out.points.reserve(by_point.size() * dimension);
    for (auto const& [p, v] : by_point)
    {
        out.points.insert(out.points.end(), p.begin(), p.end());
        out.values.push_back(v);
    }
    for (std::size_t d = 0; d < dimension; ++d)
        out.dual[d] = dual[d] != 0;
    return out;
}

template<auto opts>
Simulator<opts>::~Simulator()
{
    if (!timing_)
        return;
    int mpi_on = 0, mpi_done = 0;
    MPI_Initialized(&mpi_on);
    MPI_Finalized(&mpi_done);
    if (!mpi_on or mpi_done)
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
    unsigned long long total = 0;
    for (std::size_t ln = 0; ln < levels_.size(); ++ln)
    {
        auto& l  = levels_[ln];
        auto& ld = data_(ln);
        // patches, cells, patch ghost cells, level ghost cells, particles
        std::array<unsigned long long, 5> mine{}, all{};
        for (std::size_t i = 0; i < damn::amr::size(ld); ++i)
        {
            auto const& box   = ld.patches[i].box;
            auto const& links = l.neighbours.of[i];
            ++mine[0];
            mine[1] += static_cast<unsigned long long>(box.size());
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
        if (n_ranks_ > 1)
            MPI_Reduce(mine.data(), all.data(), static_cast<int>(mine.size()),
                       MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        ss << "lvl:" << ln << " (" << all[0] << "," << all[1] << "," << all[2] << "," << all[3]
           << ") parts(" << all[4] << "), \n";
        total += all[4];
    }
    if (rank_ != 0)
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
    ss << "time step            : " << dt_ << "\n";
    ss << "number of time steps : " << timeStepNbr_ << "\n";
    ss << "levels               : " << levels_.size() << "\n";
    return ss.str();
}

} // namespace plamn

#endif // PLAMN_SIMULATOR_SIMULATOR_ACCESS_HPP
