#ifndef PLAMN_INPUT_PROFILES_HPP
#define PLAMN_INPUT_PROFILES_HPP

// a C++ input's profiles (doc/input.md): a function of a point's coordinates made into the
//  input's Profile, called over the coordinates the initializers give, as numpy calls a Python
//  input's function over its arrays. Element-wise: a point's value from its coordinates alone

#include "plamn/initializer/data_provider.hpp"

#include "plamn/input/population.hpp"

#include "damn/core/memory/span.hpp"

#include "mkn/kul/span.hpp"

#include <concepts>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace plamn::input
{

// f(x), f(x, y) or f(x, y, z), doubles to a double: its arity the simulation's dimension (a
//  profile called with another number of coordinates throws)
template<typename F>
Profile profile(F f);

// the same value at every point
Profile constant(double value);

} // namespace plamn::input


namespace plamn::input::detail
{

template<typename F>
constexpr std::size_t profile_arity();

} // namespace plamn::input::detail


namespace plamn::input
{

template<typename F>
Profile profile(F f)
{
    std::size_t constexpr arity = detail::profile_arity<F>();
    return {.function =
                [f](initializer::Coordinates const xyz) {
                    if (xyz.size() != arity)
                        throw std::runtime_error("plamn: a profile of " + std::to_string(arity)
                                                 + " coordinates called with "
                                                 + std::to_string(xyz.size()));
                    auto const n = xyz[0].size();
                    auto values  = mkn::kul::owned_span<double, damn::core::default_span_size_t>(
                        std::vector<double>(n));
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        if constexpr (arity == 1)
                            (*values)[i] = f(xyz[0][i]);
                        else if constexpr (arity == 2)
                            (*values)[i] = f(xyz[0][i], xyz[1][i]);
                        else
                            (*values)[i] = f(xyz[0][i], xyz[1][i], xyz[2][i]);
                    }
                    return values;
                },
            .python = false};
}

inline Profile constant(double const value)
{
    return {.function =
                [value](initializer::Coordinates const xyz) {
                    return mkn::kul::owned_span<double, damn::core::default_span_size_t>(
                        std::vector<double>(xyz.empty() ? 0 : xyz[0].size(), value));
                },
            .python = false};
}

} // namespace plamn::input


namespace plamn::input::detail
{

template<typename F>
constexpr std::size_t profile_arity()
{
    if constexpr (std::invocable<F const&, double>)
        return 1;
    else if constexpr (std::invocable<F const&, double, double>)
        return 2;
    else
    {
        static_assert(std::invocable<F const&, double, double, double>,
                      "plamn::input::profile: f(x), f(x, y) or f(x, y, z)");
        return 3;
    }
}

} // namespace plamn::input::detail

#endif /* PLAMN_INPUT_PROFILES_HPP */
