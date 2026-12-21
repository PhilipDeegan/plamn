#ifndef PLAMN_INPUT_ELECTRONS_HPP
#define PLAMN_INPUT_ELECTRONS_HPP

#include "damn/core/one_of.hpp"

#include "mkn/kul/dao.hpp"

#include <cstdint>
#include <string_view>
#include <tuple>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

// the electrons as input (doc/input.md): their pressure closure
namespace plamn::input
{

enum class Closure : std::uint8_t { isothermal };

} // namespace plamn::input


template<>
struct mkn::kul::dao::names<plamn::input::Closure>
{
    static constexpr std::string_view of[] = {"isothermal"};
};


namespace plamn::input
{

// Pe = n Te, Te constant
struct Isothermal
{
    double Te = 0;

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"Te", self.Te}};
    }
};

using Electrons = damn::core::OneOf<Closure, Isothermal>;

} // namespace plamn::input

#endif /* PLAMN_INPUT_ELECTRONS_HPP */
