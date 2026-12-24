#ifndef PLAMN_INITIALIZER_DATA_PROVIDER_HPP
#define PLAMN_INITIALIZER_DATA_PROVIDER_HPP

// simulation input: the dict passed (by const&) to model constructors, and the
// user functions it carries. Whoever builds the dict owns it; there is no global.

#include "damn/core/memory/span.hpp"

#include "dict.hpp"
#include "mkn/kul/span.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace cppdict
{
/**
 * @brief reads a scoped enum stored in the dict as its underlying integer.
 *
 * overloads cppdict::get_value
 */
template<typename Enum, typename... Types>
    requires(std::is_enum_v<Enum>)
Enum get_value(Dict<Types...> const& dict, std::string const& path, Enum const default_value,
               char delimiter = '/')
{
    return static_cast<Enum>(
        get_value(dict, detail::split_string(path, delimiter), static_cast<int>(default_value)));
}
} // namespace cppdict


namespace plamn::initializer
{
// a coordinate's values, and what a user function returns for them
using Coordinate     = mkn::kul::Span<double const, damn::core::default_span_size_t>;
using FunctionResult = std::shared_ptr<mkn::kul::Span<double, damn::core::default_span_size_t>>;
// the coordinates a user function is called with: x[, y[, z]], one per dimension
using Coordinates = std::span<Coordinate const>;

// a function of space, of space and time: the simulation's dimension is the coordinates' count
using InitFunction      = std::function<FunctionResult(Coordinates)>;
using SpaceTimeFunction = std::function<FunctionResult(Coordinates, double)>;
} // namespace plamn::initializer


// a C++ function of x[, y[, z]] (dim coordinates), of x[, y[, z]], t: as an InitFunction, a
//  SpaceTimeFunction
namespace plamn::initializer::detail
{
// a function of dim coordinates called with another count: no type carries it any more
inline void check_dimension(Coordinates const xyz, std::size_t const dim)
{
    if (xyz.size() != dim)
        throw std::runtime_error("plamn: a function of " + std::to_string(dim)
                                 + " coordinates called with " + std::to_string(xyz.size()));
}
} // namespace plamn::initializer::detail


namespace plamn::initializer
{
template<std::size_t dim>
InitFunction init_function(auto f)
{
    return [f = std::move(f)](Coordinates const xyz) {
        detail::check_dimension(xyz, dim);
        return [&]<std::size_t... i>(std::index_sequence<i...>) {
            return f(xyz[i]...);
        }(std::make_index_sequence<dim>{});
    };
}
template<std::size_t dim>
SpaceTimeFunction space_time_function(auto f)
{
    return [f = std::move(f)](Coordinates const xyz, double const t) {
        detail::check_dimension(xyz, dim);
        return [&]<std::size_t... i>(std::index_sequence<i...>) {
            return f(xyz[i]..., t);
        }(std::make_index_sequence<dim>{});
    };
}

using Dict = cppdict::Dict<bool, int, std::vector<int>, double, std::vector<double>, std::size_t,
                           std::optional<std::size_t>, std::string, std::vector<std::string>,
                           InitFunction, SpaceTimeFunction>;
} // namespace plamn::initializer

#endif // PLAMN_INITIALIZER_DATA_PROVIDER_HPP
