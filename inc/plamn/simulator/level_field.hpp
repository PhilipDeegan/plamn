#ifndef PLAMN_SIMULATOR_LEVEL_FIELD_HPP
#define PLAMN_SIMULATOR_LEVEL_FIELD_HPP

// a field's values over a level, every rank's: boxes are what moves (a patch's domain box and its
//  values in C order), points are derived from them where needed: doc/simulator/level_field.md

#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"

#include <array>
#include <cstddef>
#include <format>
#include <mpi.h>
#include <numeric>
#include <utility>
#include <vector>

namespace plamn::simulator
{
// disjoint boxes covering the level's points once, each box's values in C order, box after box;
//  per direction whether the field is dual there (a point at (index + 1/2) cells)
template<std::size_t dim>
struct LevelField
{
    std::vector<damn::core::Box<int, dim>> boxes;
    std::vector<double> values;
    std::array<bool, dim> dual{};
};

// a level's patches added one by one, gathered over the ranks, then made disjoint: where patches
//  share points (primal borders), the first one added (rank by rank) keeps them
template<std::size_t dim>
class LevelFieldBuilder
{
public:
    using Box_t = damn::core::Box<int, dim>;

    // a patch's box and its values: value_at(point) for each, in C order
    void add(Box_t const& box, auto&& value_at);
    void dual(std::size_t const d, bool const is) { dual_[d] |= is; }
    // every rank's boxes and values on every rank (collective)
    void gather(MPI_Comm comm = MPI_COMM_WORLD);
    LevelField<dim> build() const;

private:
    std::vector<Box_t> boxes_;
    std::vector<double> values_; // each box's, C order
    std::array<int, dim> dual_{};
};



template<std::size_t dim>
void LevelFieldBuilder<dim>::add(Box_t const& box, auto&& value_at)
{
    boxes_.push_back(box);
    damn::core::for_each_point(box, [&](auto const& p) { values_.push_back(value_at(p)); });
}

template<std::size_t dim>
void LevelFieldBuilder<dim>::gather(MPI_Comm const comm)
{
    int n_ranks = 1;
    MPI_Comm_size(comm, &n_ranks);
    if (n_ranks == 1)
        return;
    MPI_Allreduce(MPI_IN_PLACE, dual_.data(), static_cast<int>(dim), MPI_INT, MPI_MAX, comm);
    auto const all = [&]<typename T>(std::vector<T> const& v, MPI_Datatype const type,
                                     int const per) {
        int const n = static_cast<int>(v.size()) * per;
        std::vector<int> counts(static_cast<std::size_t>(n_ranks)), displs(counts.size());
        MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
        std::partial_sum(counts.begin(), counts.end() - 1, displs.begin() + 1);
        std::vector<T> out(static_cast<std::size_t>((displs.back() + counts.back()) / per));
        MPI_Allgatherv(v.data(), n, type, out.data(), counts.data(), displs.data(), type, comm);
        return out;
    };
    static_assert(sizeof(Box_t) == 2 * dim * sizeof(int), "a box: its lower and upper ints");
    boxes_  = all(boxes_, MPI_INT, static_cast<int>(2 * dim));
    values_ = all(values_, MPI_DOUBLE, 1);
}

template<std::size_t dim>
LevelField<dim> LevelFieldBuilder<dim>::build() const
{
    LevelField<dim> out;
    for (std::size_t d = 0; d < dim; ++d)
        out.dual[d] = dual_[d] != 0;
    std::size_t first = 0; // box i's first value
    for (std::size_t i = 0; i < boxes_.size(); ++i)
    {
        auto const& box = boxes_[i];
        std::vector<Box_t> pieces{box}; // what the boxes before it leave of it
        for (std::size_t j = 0; j < i; ++j)
        {
            if (!(box * boxes_[j])) // disjoint, most pairs: no pieces made
                continue;
            std::vector<Box_t> left;
            for (auto const& piece : pieces)
                for (auto const& rest : piece.remove(boxes_[j]))
                    left.push_back(rest);
            pieces = std::move(left);
        }
        auto const shape = box.shape();
        for (auto const& piece : pieces)
        {
            out.boxes.push_back(piece);
            damn::core::for_each_point(piece, [&](auto const& p) {
                std::size_t at = 0; // p's place in box, C order
                for (std::size_t d = 0; d < dim; ++d)
                    at = at * static_cast<std::size_t>(shape[d])
                         + static_cast<std::size_t>(p[d] - box.lower[d]);
                out.values.push_back(values_[first + at]);
            });
        }
        first += box.size();
    }
    return out;
}

} // namespace plamn::simulator

#endif // PLAMN_SIMULATOR_LEVEL_FIELD_HPP
