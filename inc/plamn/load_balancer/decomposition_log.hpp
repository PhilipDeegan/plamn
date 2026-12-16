#ifndef PLAMN_LOAD_BALANCER_DECOMPOSITION_LOG_HPP
#define PLAMN_LOAD_BALANCER_DECOMPOSITION_LOG_HPP

// the decomposition log's state: where it is written, how often, the last hierarchy it wrote, and
//  the patches' busy time since: doc/simulator/simulator_decomposition.md

// IWYU pragma: no_forward_declare damn::core::Box

#include "damn/amr/hierarchy.hpp"
#include "damn/core/geometry/box_spans.hpp"

#include <array>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>


namespace plamn::load_balancer
{
template<std::size_t dim>
struct DecompositionLog
{
    using Key_t = std::array<int, 2 * dim>;

    std::string path{}; // empty: off
    int every = 0;
    std::optional<damn::amr::Hierarchy<dim>> last{}; // the last line's
    // busy time: seconds of each patch's work in a hybrid level's advance (outside the exchanges),
    //  by level and patch box, since the last line
    bool timing    = false;
    int steps_then = 0; // the steps at the last line
    std::vector<std::map<Key_t, double>> busy{};

    double& busy_of(std::size_t ln, damn::core::Box<int, dim> const& box);
};

// a box as the busy time's key: its lower corner, then its upper
template<std::size_t dim>
std::array<int, 2 * dim> key_of(damn::core::Box<int, dim> const& box);



template<std::size_t dim>
double& DecompositionLog<dim>::busy_of(std::size_t const ln, damn::core::Box<int, dim> const& box)
{
    if (busy.size() <= ln)
        busy.resize(ln + 1);
    return busy[ln][key_of(box)];
}

template<std::size_t dim>
std::array<int, 2 * dim> key_of(damn::core::Box<int, dim> const& box)
{
    std::array<int, 2 * dim> key{};
    for (std::size_t i = 0; i < dim; ++i)
    {
        key[i]       = box.lower[i];
        key[dim + i] = box.upper[i];
    }
    return key;
}

} // namespace plamn::load_balancer

#endif // PLAMN_LOAD_BALANCER_DECOMPOSITION_LOG_HPP
