#ifndef PLAMN_AMR_REFINE_HPP
#define PLAMN_AMR_REFINE_HPP

// refine operators (ratio 2) over plamn's resources: doc/amr/refine.md

#include "plamn/core/data/particles/particle.hpp"
#include "plamn/core/data/particles/particles_layout.hpp"
#include "plamn/core/models/quantities/quantity.hpp"

#include "plamn/amr/device_items.hpp" // IWYU pragma: keep (GPU builds: splits_on_device)
#include "plamn/amr/resources.hpp"
#include "plamn/amr/split/splitter.hpp"

#include "damn/amr/field_resource.hpp"
#include "damn/amr/inter_level.hpp" // IWYU pragma: keep (GPU builds: DeviceItemBlock)
#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/fan_out.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/scratch.hpp"
#include "damn/core/suboptimal.hpp"

#include "mkn/gpu.hpp"
#include "phlop/timing/scope.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace plamn::amr::detail
{
// one direction's stencil: coarse offsets from the anchor floor(fine / 2), and weights
struct Row
{
    std::array<std::pair<int, double>, 3> points{};
    std::size_t size = 0;
};

MKN_KUL_FN_SIG_ALL_RET inline Row refine_row(core::Centering const centering, int const fine)
{
    bool const odd = (fine % 2) != 0;
    if (centering == core::Centering::primal)
        return odd ? Row{{{{0, .5}, {1, .5}, {0, 0.}}}, 2} : Row{{{{0, 1.}, {0, 0.}, {0, 0.}}}, 1};
    double const sign = odd ? 1 : -1; // right, left child
    return Row{{{{-1, -sign / 8}, {0, 1.}, {1, sign / 8}}}, 3};
}

// p's offset in box, C order (the last direction contiguous)
template<std::size_t dim>
MKN_KUL_FN_SIG_ALL_RET std::size_t c_flat(damn::core::Box<int, dim> const& box,
                                          damn::core::Point<int, dim> const& p)
{
    std::size_t i = 0;
    for (std::size_t d = 0; d < dim; ++d)
        i = i * static_cast<std::size_t>(box.upper[d] - box.lower[d] + 1)
            + static_cast<std::size_t>(p[d] - box.lower[d]);
    return i;
}
} // namespace plamn::amr::detail


namespace plamn::amr
{
struct FieldRefiner
{
    int stencil = 1; // coarse points around the coarsened target

    // span by span along the last direction (memory order, the fine field's and the coarse
    //  values'): the other directions' stencil is the span's, each of its coarse points a
    //  coefficient and a coarse row; the last direction's is one of two by a fine point's parity.
    //  The sum in the per point order: the last direction's offsets outermost, then the others
    //  with the first fastest, each coefficient their weights' product in direction order
    template<typename Field, std::uint32_t gw, typename T>
    void operator()(damn::amr::FieldResource<Field, gw>& dst,
                    damn::core::Box<int, Field::dimension> const& cells,
                    damn::core::Box<int, Field::dimension> const& box,
                    damn::amr::BoxValues<T const, Field::dimension> const& coarse) const
    {
        auto constexpr dim   = Field::dimension;
        auto constexpr last  = dim - 1;
        auto const centering = damn::core::centering<dim>(*dst.field);
        detail::Row const by_parity[2]{detail::refine_row(centering[last], 0),
                                       detail::refine_row(centering[last], 1)};
        struct Line
        {
            double coef;  // the other directions' weights' product
            T const* row; // the coarse row's value at coarse.box.lower[last]
        };
        // up to 3 points a direction: 3^(dim - 1) lines
        std::array<Line, dim == 1 ? 1 : dim == 2 ? 3 : 9> lines;

        damn::core::for_each_span(box, [&](auto const& start, std::uint32_t const size) {
            std::array<detail::Row, dim> rows; // the other directions' (rows[last] unused)
            for (std::size_t d = 0; d != last; ++d)
                rows[d] = detail::refine_row(centering[d], start[d]);
            auto anchor  = damn::core::floor_div(damn::core::Point<int, dim>{start}, 2);
            anchor[last] = coarse.box.lower[last];

            std::size_t n = 0;
            std::array<std::size_t, dim> at{}; // a point of the other directions' product
            while (true)
            {
                auto q      = anchor;
                double coef = 1;
                for (std::size_t d = 0; d != last; ++d)
                {
                    q[d] += rows[d].points[at[d]].first;
                    coef *= rows[d].points[at[d]].second;
                }
                lines[n++]    = Line{coef, &coarse(q)};
                std::size_t d = 0;
                for (; d != last and ++at[d] == rows[d].size; ++d)
                    at[d] = 0;
                if (d == last)
                    break;
            }

            damn::core::Point<int, dim> const first{start};
            T* const out = &value(dst, cells, first);
            assert(size < 2 or [&] { // the fine field's span contiguous too
                auto next = first;
                ++next[last];
                return &value(dst, cells, next) == out + 1;
            }());
            int x = start[last];
            for (std::uint32_t j = 0; j < size; ++j, ++x)
            {
                auto const& r = by_parity[x & 1]; // odd: 1, negatives too
                auto const a  = damn::core::floor_div(x, 2) - coarse.box.lower[last];
                T sum{0};
                for (std::size_t k = 0; k < r.size; ++k)
                    for (std::size_t l = 0; l < n; ++l)
                        sum += (lines[l].coef * r.points[k].second)
                               * lines[l].row[a + r.points[k].first];
                out[j] = sum;
            }
        });
    }

    // the device path (damn::amr::RefinesFieldOnDevice): a fine field's points set in one launch
    //  per pair, each as operator()'s sum (its terms in the same order)
    template<std::size_t dim>
    struct Target
    {
        double* out;
        damn::core::Box<int, dim> out_box; // the fine field's ghost box
        double const* in;
        damn::core::Box<int, dim> in_box; // the coarse values'
        std::array<core::Centering, dim> centering;
        bool operator==(Target const&) const = default;
    };

    template<typename Field, std::uint32_t gw>
        requires(Field::is_c_ordered and damn::amr::FieldResource<Field, gw>::on_device)
    auto device_target(damn::amr::FieldResource<Field, gw>& dst,
                       damn::core::Box<int, Field::dimension> const& cells,
                       damn::core::Box<int, Field::dimension> const& /*box*/,
                       damn::amr::BoxValues<double const, Field::dimension> const& coarse) const
    {
        auto const out = box_span(dst, cells);
        return Target<Field::dimension>{out.ptr, out.box, coarse.data, coarse.box,
                                        damn::core::centering<Field::dimension>(*dst.field)};
    }

    template<std::size_t dim>
    MKN_KUL_FN_SIG_ALL static void refine_point(Target<dim> const& t,
                                                damn::core::Point<int, dim> const& p)
    {
        auto constexpr last = dim - 1;
        std::array<detail::Row, dim> rows;
        for (std::size_t d = 0; d != dim; ++d)
            rows[d] = detail::refine_row(t.centering[d], p[d]);
        auto const anchor = damn::core::floor_div(p, 2);
        double sum        = 0;
        for (std::size_t k = 0; k < rows[last].size; ++k)
        {
            std::array<std::size_t, dim> at{}; // the other directions' product, the first fastest
            while (true)
            {
                auto q      = anchor;
                double coef = 1;
                for (std::size_t d = 0; d != last; ++d)
                {
                    q[d] += rows[d].points[at[d]].first;
                    coef *= rows[d].points[at[d]].second;
                }
                q[last] += rows[last].points[k].first;
                sum += (coef * rows[last].points[k].second) * t.in[detail::c_flat(t.in_box, q)];
                std::size_t d = 0;
                for (; d != last and ++at[d] == rows[d].size; ++d)
                    at[d] = 0;
                if (d == last)
                    break;
            }
        }
        t.out[detail::c_flat(t.out_box, p)] = sum;
    }
};


// a fine point from the coarse point under it, piecewise constant (cell centred values: the
//  coarse cell's, as the MHD primitives a hybrid level over an MHD one loads its particles from)
struct CellInjector
{
    int stencil = 0;

    template<typename Field, std::uint32_t gw, typename T>
    void operator()(damn::amr::FieldResource<Field, gw>& dst,
                    damn::core::Box<int, Field::dimension> const& cells,
                    damn::core::Box<int, Field::dimension> const& box,
                    damn::amr::BoxValues<T const, Field::dimension> const& coarse) const
    {
        damn::core::for_each_point(box, [&](auto const& p) {
            value(dst, cells, p) = coarse(damn::core::floor_div(p, 2));
        });
    }
};


// after FieldRefiner over region (whole coarse cells), the faces inside each coarse cell
//  corrected so its fine cells' divergences are the coarse cell's: doc/amr/refine.md
// cells, dx: the fine patch's
template<typename Resource, std::size_t dim>
void divergence_free_touch_up(std::array<Resource*, 3> const& B,
                              damn::core::Box<int, dim> const& cells,
                              damn::core::Box<int, dim> const& region,
                              std::array<double, dim> const& dx)
{
    using Point = damn::core::Point<int, dim>;
    for (std::size_t d = 0; d < dim; ++d)
        if (region.lower[d] % 2 != 0 or region.upper[d] % 2 == 0)
            throw std::runtime_error("plamn::amr::divergence_free_touch_up: the region is not "
                                     "whole coarse cells");

    auto const unit = [](std::size_t const d) {
        Point e{};
        e[d] = 1;
        return e;
    };

    // the fine cells' divergences before any correction
    auto const shape = region.shape();
    auto const index = [&](Point const& c) {
        std::size_t i = 0, stride = 1;
        for (std::size_t d = 0; d < dim; ++d)
        {
            i += static_cast<std::size_t>(c[d] - region.lower[d]) * stride;
            stride *= static_cast<std::size_t>(shape[d]);
        }
        return i;
    };
    damn::core::Scratch<double> div{
        static_cast<std::size_t>(region.size())}; // every value set below
    damn::core::for_each_point(region, [&](auto const& c) {
        double v = 0;
        for (std::size_t d = 0; d < dim; ++d)
            v += (value(*B[d], cells, c + unit(d)) - value(*B[d], cells, c)) / dx[d];
        div[index(c)] = v;
    });

    for (std::size_t normal = 0; normal < dim; ++normal)
    {
        auto& Bn = *B[normal];
        // the faces inside the region's coarse cells: odd along the normal
        damn::core::for_each_point(domain_box(Bn, region), [&](auto const& face) {
            if (face[normal] % 2 == 0)
                return;
            // divergence jump across the face, between the cells shifted by shift
            auto const jump = [&](Point const& shift) {
                auto const high = face + shift;
                return div[index(high)] - div[index(high - unit(normal))];
            };
            // one fine cell toward the sibling inside the same coarse cell
            auto const toward = [&](std::size_t const d) {
                Point s{};
                s[d] = face[d] % 2 != 0 ? -1 : 1;
                return s;
            };
            auto& b = value(Bn, cells, face);
            if constexpr (dim == 1)
                b += dx[normal] * jump(Point{}) / 2.0;
            else if constexpr (dim == 2)
                b += dx[normal] * (3.0 * jump(Point{}) + jump(toward(1 - normal))) / 8.0;
            else
            {
                std::array<std::size_t, 2> t{};
                for (std::size_t d = 0, k = 0; d < dim; ++d)
                    if (d != normal)
                        t[k++] = d;
                auto const t1 = toward(t[0]), t2 = toward(t[1]);
                b += dx[normal]
                     * (7.0 * jump(Point{}) + 2.0 * jump(t1) + 2.0 * jump(t2) + jump(t1 + t2))
                     / 24.0;
            }
        });
    }
}


// a patch's B and its level ghost regions (whole coarse cells, FieldRefiner over them)
template<typename Resource, std::size_t dim>
struct TouchUpPatch
{
    std::array<Resource, 3> B;
    damn::core::Box<int, dim> cells;
    std::span<damn::core::Box<int, dim> const> regions;
};

// every patch's regions touched up (divergence_free_touch_up): the patches as tasks
template<typename Resource, std::size_t dim>
    requires(!Resource::on_device)
void divergence_free_touch_up(std::span<TouchUpPatch<Resource, dim>> const patches,
                              std::array<double, dim> const& dx);
// on the device: the level's regions in two launches, their divergences then their faces
template<typename Resource, std::size_t dim>
    requires(Resource::on_device)
void divergence_free_touch_up(std::span<TouchUpPatch<Resource, dim>> const patches,
                              std::array<double, dim> const& dx);
} // namespace plamn::amr


namespace plamn::amr::detail
{
// a region on the device: B's components along the first dim directions, their ghost
//  boxes, its divergences' offset in the level's
template<std::size_t dim>
struct TouchUpRegion
{
    std::array<double*, dim> b;
    std::array<damn::core::Box<int, dim>, dim> b_box;
    damn::core::Box<int, dim> region;
    std::size_t first;
    bool operator==(TouchUpRegion const&) const = default;
};

// the point at C order offset i of box
template<std::size_t dim>
MKN_KUL_FN_SIG_ALL_RET damn::core::Point<int, dim> c_point(damn::core::Box<int, dim> const& box,
                                                           std::size_t i)
{
    damn::core::Point<int, dim> p{};
    for (std::size_t d = dim; d-- > 0;)
    {
        auto const n = static_cast<std::size_t>(box.upper[d] - box.lower[d] + 1);
        p[d]         = box.lower[d] + static_cast<int>(i % n);
        i /= n;
    }
    return p;
}

// the last region whose cells start at or before g
template<std::size_t dim>
MKN_KUL_FN_SIG_ALL_RET std::size_t region_of(TouchUpRegion<dim> const* const regions,
                                             std::size_t const n, std::size_t const g)
{
    std::size_t lo = 0, hi = n;
    while (hi - lo > 1)
        if (auto const mid = (lo + hi) / 2; regions[mid].first <= g)
            lo = mid;
        else
            hi = mid;
    return lo;
}
} // namespace plamn::amr::detail


namespace plamn::amr
{
template<typename Resource, std::size_t dim>
    requires(!Resource::on_device)
void divergence_free_touch_up(std::span<TouchUpPatch<Resource, dim>> const patches,
                              std::array<double, dim> const& dx)
{
    damn::core::fan_out(patches.size(), [&](std::size_t const i) {
        auto& patch = patches[i];
        for (auto const& region : patch.regions)
            divergence_free_touch_up(std::array{&patch.B[0], &patch.B[1], &patch.B[2]}, patch.cells,
                                     region, dx);
    });
}

template<typename Resource, std::size_t dim>
    requires(Resource::on_device)
void divergence_free_touch_up(std::span<TouchUpPatch<Resource, dim>> const patches,
                              std::array<double, dim> const& dx)
{
#if DAMN_HAVE_MKN_GPU
    using Region = detail::TouchUpRegion<dim>;
    using Point  = damn::core::Point<int, dim>;
    static thread_local std::vector<Region> now, host; // host: the device table's
    static thread_local damn::core::gpu::Vec_t<Region> table;
    static thread_local damn::core::gpu::Vec_t<double> div; // grown, never read on the host
    now.clear();
    std::size_t cells = 0;
    for (auto& patch : patches)
        for (auto const& region : patch.regions)
        {
            for (std::size_t d = 0; d < dim; ++d)
                if (region.lower[d] % 2 != 0 or region.upper[d] % 2 == 0)
                    throw std::runtime_error("plamn::amr::divergence_free_touch_up: the region is "
                                             "not whole coarse cells");
            Region r{};
            for (std::size_t d = 0; d < dim; ++d)
            {
                auto const s = box_span(patch.B[d], patch.cells);
                r.b[d] = s.ptr, r.b_box[d] = s.box;
            }
            r.region = region, r.first = cells;
            cells += static_cast<std::size_t>(region.size());
            now.push_back(r);
        }
    if (cells == 0)
        return;
    if (now != host) // the fields moved, or other regions: given again
    {
        host = now;
        table.assign(host.begin(), host.end());
    }
    if (div.size() < cells)
        div.resize(cells);
    auto const* const T = table.data();
    std::size_t const n = table.size();
    auto* const D       = div.data();
    auto const unit     = [] DAMN_ALL(std::size_t const d) {
        Point e{};
        e[d] = 1;
        return e;
    };
    // as the host's: the fine cells' divergences before any correction, then each face inside
    //  a coarse cell (the cell above it along its normal odd there) from them
    damn::core::gpu::DeviceLauncher<mkn::gpu::Guess, /*sync=*/false>{cells}([=] DAMN_ALL() {
        auto const g = damn::kernel::idx();
        if (g >= cells)
            return;
        auto const& r = T[detail::region_of(T, n, g)];
        auto const c  = detail::c_point(r.region, g - r.first);
        double v      = 0;
        for (std::size_t d = 0; d < dim; ++d)
            v += (r.b[d][detail::c_flat(r.b_box[d], c + unit(d))]
                  - r.b[d][detail::c_flat(r.b_box[d], c)])
                 / dx[d];
        D[g] = v;
    });
    damn::kernel::launch(cells, [=] DAMN_ALL() {
        auto const g = damn::kernel::idx();
        if (g >= cells)
            return;
        auto const& r   = T[detail::region_of(T, n, g)];
        auto const face = detail::c_point(r.region, g - r.first);
        auto const at   = [&](Point const& c) { return D[r.first + detail::c_flat(r.region, c)]; };
        auto const toward = [&](std::size_t const d) {
            Point s{};
            s[d] = face[d] % 2 != 0 ? -1 : 1;
            return s;
        };
        for (std::size_t normal = 0; normal < dim; ++normal)
        {
            if (face[normal] % 2 == 0)
                continue;
            auto const jump = [&](Point const& shift) {
                auto const high = face + shift;
                return at(high) - at(high - unit(normal));
            };
            auto& b = r.b[normal][detail::c_flat(r.b_box[normal], face)];
            if constexpr (dim == 1)
                b += dx[normal] * jump(Point{}) / 2.0;
            else if constexpr (dim == 2)
                b += dx[normal] * (3.0 * jump(Point{}) + jump(toward(1 - normal))) / 8.0;
            else
            {
                std::array<std::size_t, 2> t{};
                for (std::size_t d = 0, k = 0; d < dim; ++d)
                    if (d != normal)
                        t[k++] = d;
                auto const t1 = toward(t[0]), t2 = toward(t[1]);
                b += dx[normal]
                     * (7.0 * jump(Point{}) + 2.0 * jump(t1) + 2.0 * jump(t2) + jump(t1 + t2))
                     / 24.0;
            }
        }
    });
#else
    (void)patches, (void)dx;
    throw std::runtime_error("plamn::amr::divergence_free_touch_up: no device");
#endif
}


// a coarse particle's position on the fine grid
template<std::size_t dim>
MKN_KUL_FN_SIG_RET core::ParticlePosition<dim> to_fine_grid(core::Particle<dim> const& p) DAMN_ALL
{
    core::ParticlePosition<dim> fine{p.iCell(), p.delta()};
    for (std::size_t d = 0; d < dim; ++d)
    {
        auto const fine_delta     = p.delta()[d] * refinementRatio;
        auto const fine_delta_int = static_cast<int>(fine_delta);
        fine._iCell[d]            = p.iCell()[d] * refinementRatio + fine_delta_int;
        fine._delta[d]            = fine_delta - fine_delta_int;
    }
    return fine;
}
} // namespace plamn::amr


namespace plamn::amr::detail
{
// a GPU array whose layout splits on the host (core::splits_on_device): marked once
template<typename Particles>
void host_split()
{
}
template<typename Particles>
    requires(Particles::alloc_mode == damn::AllocatorMode::GPU_UNIFIED
             and !core::splits_on_device(Particles::layout_mode))
void host_split()
{
    DAMN_SUBOPTIMAL("ParticleSplitter: a GPU array split on the host (core::splits_on_device)");
}
} // namespace plamn::amr::detail


namespace plamn::amr
{
template<typename Splitter>
struct ParticleSplitter
{
    // coarse cells around the coarsened target holding every parent with a child in it
    int stencil = (splitBoxGrowth<Splitter>() + 1) / 2;
    Splitter split{};

    // one at a time
    template<typename Particles, std::uint32_t gw, typename Particle>
    void operator()(ParticleResource<Particles, gw>& dst,
                    damn::core::Box<int, Particles::dimension> const&,
                    damn::core::Box<int, Particles::dimension> const& box,
                    std::span<Particle const> const coarse,
                    damn::core::Point<int, Particles::dimension> const& shift) const
    {
        detail::host_split<Particles>();
        for_each_child_(box, coarse, shift,
                        [&](auto const& child) { dst.particles->emplace_back(child); });
    }

    // chunked arrays: the children staged, appended once after the refine's last piece
    //  (items_appended: expected per cell, room reserved once). Appended per piece, each piece
    //  reaching an array would reserve, and lay it out again when short (refined levels start
    //  without gaps): a sort per piece, not per refine
    template<typename Particles, std::uint32_t gw, typename Particle>
        requires(core::is_chunked(Particles::layout_mode)) // items_appended flushes the stage
                and requires(Particles& ps, std::vector<Particle>& all) { ps.append_all(all); }
    void operator()(ParticleResource<Particles, gw>& dst,
                    damn::core::Box<int, Particles::dimension> const&,
                    damn::core::Box<int, Particles::dimension> const& box,
                    std::span<Particle const> const coarse,
                    damn::core::Point<int, Particles::dimension> const& shift) const
    {
        detail::host_split<Particles>();
        auto& children = staged_children<Particle>()[dst.particles];
        for_each_child_(box, coarse, shift, [&](auto const& child) { children.push_back(child); });
    }

#if DAMN_HAVE_GPU
    // unified memory chunked arrays and tile sets: a piece's parents packed on the device, split
    //  there (device_split.hpp)
    template<typename Particles, std::uint32_t gw>
        requires(detail::splits_on_device<Particles>)
    void operator()(ParticleResource<Particles, gw>& dst,
                    damn::core::Box<int, Particles::dimension> const&,
                    damn::core::Box<int, Particles::dimension> const& box,
                    damn::amr::DeviceItemBlock<Particles::dimension> const& block) const;
#endif

private:
    // fn(child) for each child of the coarse particles (shifted) in box
    template<std::size_t dim, typename Particle>
    void for_each_child_(damn::core::Box<int, dim> const& box,
                         std::span<Particle const> const coarse,
                         damn::core::Point<int, dim> const& shift, auto&& fn) const
    {
        struct Buffer // AoS, for the split patterns
        {
            std::array<Particle, Splitter::nbRefinedPart> particles{};
            auto begin() { return particles.begin(); }
            auto size() const { return particles.size(); }
        } children;

        for (auto parent : coarse)
        {
            for (std::size_t d = 0; d < dim; ++d)
                parent.iCell()[d] += shift[d];
            split(to_fine_grid(parent), parent, children);
            for (auto const& child : children.particles)
                if (damn::core::isIn(damn::core::Point<int, dim>{child.iCell()}, box))
                    fn(child);
        }
    }
};
} // namespace plamn::amr

#include "plamn/amr/device_split.hpp" // IWYU pragma: export

#endif // PLAMN_AMR_REFINE_HPP
