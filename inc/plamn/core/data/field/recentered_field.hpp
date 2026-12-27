#ifndef PLAMN_CORE_DATA_FIELD_RECENTERED_FIELD_HPP
#define PLAMN_CORE_DATA_FIELD_RECENTERED_FIELD_HPP

#include "plamn/core/data/grid/layout_defs.hpp"
#include "plamn/core/def.hpp"
#include "plamn/core/models/quantities/quantity.hpp"

#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/point.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace plamn::core
{

/**
 * @brief Read-only view of a field as if it had another centering.
 *
 * Values are computed when read by linear interpolation. Nothing is allocated.
 *
 * Primal -> dual is valid on every index. Dual -> primal is not valid on the outermost
 * primal ghost node of each side (asserted in debug builds).
 *
 * Centerings are compared on every read: meant for reading whole fields (diagnostics,
 * tagging), not for solver loops, which use the compile-time project<src, dst>.
 *
 * Holds a copy of the Field (pointer and shape): rebuild it once the field is set on
 * another patch.
 */
template<typename Field>
class RecenteredField
{
public:
    static constexpr auto dimension = Field::dimension;
    using value_type                = Field::value_type;

    RecenteredField(Field const& field, std::array<Centering, dimension> const& destination,
                    auto const& layout)
        : field_{field}
        , source_{::plamn::core::centering(layout, field)} // the member centering() hides it
        , destination_{destination}
    {
    }

    template<typename... Indexes>
    MKN_KUL_FN_SIG_RET value_type operator()(Indexes... indexes) const
        requires(sizeof...(Indexes) == dimension && (std::is_integral_v<Indexes> && ...))
    {
        return (*this)(
            std::array<std::uint32_t, dimension>{static_cast<std::uint32_t>(indexes)...});
    }

    MKN_KUL_FN_SIG_RET value_type
    operator()(std::array<std::uint32_t, dimension> const& index) const
    {
        return averageFrom_<0>(index);
    }

    MKN_KUL_FN_SIG_RET auto const& centering() const { return destination_; }

private:
    // the tensor product of the 1D recentering, a direction per recursion
    template<std::size_t d>
    value_type averageFrom_(std::array<std::uint32_t, dimension> const& node) const
    {
        if constexpr (d == dimension)
            return field_(node);
        else
        {
            if (source_[d] == destination_[d])
                return averageFrom_<d + 1>(node);

            auto lower = node;
            auto upper = node;
            if (source_[d] == Centering::primal)
                upper[d] += 1;
            else
            {
                assert(node[d] > 0 and node[d] < field_.shape()[d]);
                lower[d] -= 1;
            }
            return 0.5 * (averageFrom_<d + 1>(lower) + averageFrom_<d + 1>(upper));
        }
    }

    Field field_;
    std::array<Centering, dimension> source_;
    std::array<Centering, dimension> destination_;
};


template<auto source, auto destination, typename Field>
class CompileTimeRecenteredField
{
public:
    static constexpr auto dimension = Field::dimension;
    using value_type                = Field::value_type;

    CompileTimeRecenteredField(Field const& field, auto const& layout)
        : field_{field}
    {
        if (::plamn::core::centering(layout, field) != source)
            throw std::runtime_error(
                "CompileTimeRecenteredField: field centering does not match the source centering: "
                + field.name());
    }

    template<typename... Indexes>
    MKN_KUL_FN_SIG_RET value_type operator()(Indexes... indexes) const
        requires(sizeof...(Indexes) == dimension && (std::is_integral_v<Indexes> && ...))
    {
        return (*this)(
            std::array<std::uint32_t, dimension>{static_cast<std::uint32_t>(indexes)...});
    }

    MKN_KUL_FN_SIG_RET value_type
    operator()(std::array<std::uint32_t, dimension> const& index) const
    {
        for (std::size_t d = 0; d < dimension; ++d)
            if (source[d] == Centering::dual and destination[d] == Centering::primal)
                assert(index[d] > 0 and index[d] < field_.shape()[d]);
        return project<source, destination>(field_,
                                            damn::core::Point<std::size_t, dimension>{index});
    }

private:
    Field field_;
};

} // namespace plamn::core

#endif
