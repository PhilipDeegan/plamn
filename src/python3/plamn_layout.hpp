#ifndef PLAMN_PYTHON3_PLAMN_LAYOUT_HPP
#define PLAMN_PYTHON3_PLAMN_LAYOUT_HPP

// a patch layout as Python holds it: a layout points at its simulator's tiling and clusters
//  (PatchLayout::tiling, ::clusters), so Python's copy owns its own, shared between its copies:
//  it outlives the simulator, and particles made on it are tiled as the simulation's

#include "plamn/core/data/clusters.hpp"

#include "damn/core/data/tiles/tiling_options.hpp"

#include <memory>

namespace plamn::python3
{

template<typename Layout_t>
struct PyLayout
{
    PyLayout() = default;
    explicit PyLayout(Layout_t const& of)
        : tiling_{of.tiling ? std::make_shared<damn::core::TilingSpec const>(*of.tiling) : nullptr}
        , clusters_{of.clusters ? std::make_shared<core::ClustersSpec const>(*of.clusters)
                                : nullptr}
        , layout_{of}
    {
        layout_.tiling   = tiling_.get();
        layout_.clusters = clusters_.get();
    }

    Layout_t const& operator*() const { return layout_; }
    Layout_t const* operator->() const { return &layout_; }

private:
    std::shared_ptr<damn::core::TilingSpec const> tiling_;
    std::shared_ptr<core::ClustersSpec const> clusters_;
    Layout_t layout_{};
};

} // namespace plamn::python3

#endif /*PLAMN_PYTHON3_PLAMN_LAYOUT_HPP*/
