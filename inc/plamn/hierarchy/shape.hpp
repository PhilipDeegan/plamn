#ifndef PLAMN_HIERARCHY_SHAPE_HPP
#define PLAMN_HIERARCHY_SHAPE_HPP

// how a level's boxes become patches: their sizes, the tiling and clusters every layout points
//  at, the levels decomposed together ahead of their making: doc/hierarchy/hierarchy.md

// IWYU pragma: no_forward_declare plamn::hierarchy::Hierarchy
// IWYU pragma: no_forward_declare damn::core::Box
// IWYU pragma: no_include "damn/core/geometry/box_spans.hpp"
// IWYU pragma: no_include <format>

#include "plamn/initializer/data_provider.hpp"

#include "plamn/core/data/clusters.hpp"

#include "plamn/hierarchy/hierarchy.hpp"

#include "damn/amr/cartesian/patch_shape.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/geometry/box.hpp" // IWYU pragma: keep (Box)

#include "dict.hpp"
#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace plamn::hierarchy
{
template<std::size_t dim>
struct Shape
{
    damn::amr::cartesian::PatchShape<dim> patches{}; // the input's patch sizes (patch_shape_from)
    damn::core::TilingSpec tiling{};                 // simulation/tiling: every layout points at it
    core::ClustersSpec clusters{}; // simulation/clusters: every layout points at it
    // levels decomposed together (finest, aligned) where every level's boxes are known
    //  (initialization with pretag or tag_boxes, rebalance), taken by damn::amr::decompose_level,
    //  then cleared
    std::vector<damn::amr::Level<dim>> planned{};
};

// amr: the input's simulation/AMR. largest_patch_size, else each level's domain (level 0's cells
//  on a refined level cut its boxes in 2^dim per level); smallest_patch_size, else damn's
template<std::size_t dim>
MKN_KUL_FN_SIG_RET damn::amr::cartesian::PatchShape<dim>
patch_shape_from(initializer::Dict const& amr, damn::amr::Hierarchy<dim> const& boxes);
// the layout of a patch of level ln over box (that level's cells)
template<typename Layout_t, std::size_t dim>
MKN_KUL_FN_SIG_RET Layout_t layout_of(Hierarchy<dim> const& h, Shape<dim> const& shape, int ln,
                                      damn::core::Box<int, dim> const& box);



template<typename Layout_t, std::size_t dim>
Layout_t layout_of(Hierarchy<dim> const& h, Shape<dim> const& shape, int const ln,
                   damn::core::Box<int, dim> const& box)
{
    return Layout_t{box,
                    damn::amr::mesh_size(h.boxes, ln),
                    damn::amr::position(h.boxes, ln, box.lower),
                    ln,
                    &shape.tiling,
                    &shape.clusters};
}

template<std::size_t dim>
damn::amr::cartesian::PatchShape<dim> patch_shape_from(initializer::Dict const& amr,
                                                       damn::amr::Hierarchy<dim> const& boxes)
{
    using Size         = damn::amr::cartesian::PatchShape<dim>::Size;
    auto const size_of = [](auto const& cells, std::string const& name) {
        Size size{};
        for (std::size_t i = 0; i < dim; ++i)
        {
            if (cells[i] < 1)
                throw std::runtime_error("plamn: " + name + " above 0 per direction");
            size[i] = static_cast<std::size_t>(cells[i]);
        }
        return size;
    };
    auto const input = [&](std::string const& name) {
        return size_of(amr[name].template to<std::vector<int>>(), name);
    };
    damn::amr::cartesian::PatchShape<dim> shape{
        .largest = size_of(boxes.domain.shape().toArray(), "the domain")};
    if (amr.contains("smallest_patch_size"))
        shape.smallest = input("smallest_patch_size");
    if (amr.contains("largest_patch_size"))
        shape.largest = input("largest_patch_size");
    else
        for (auto [ln, box] = std::pair{0, boxes.domain}; ln < boxes.max_levels;
             ++ln, box = damn::core::refine(box, boxes.ratio))
            shape.per_level.push_back(size_of(box.shape().toArray(), "a level's domain"));
    return shape;
}

} // namespace plamn::hierarchy

#endif // PLAMN_HIERARCHY_SHAPE_HPP
