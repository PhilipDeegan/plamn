#ifndef PLAMN_INPUT_OHM_HPP
#define PLAMN_INPUT_OHM_HPP

#include "mkn/kul/dao.hpp"

#include <cstdint>
#include <string_view>
#include <tuple>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

// Ohm's law's dissipation (doc/input.md): resistivity and hyper resistivity, the latter's mode
namespace plamn::input
{

struct Ohm
{
    // hyper resistivity: nu everywhere, or spatial: nu scaled by |B| / n and 1 / 4^level
    //  (count: the number of modes, not one; kul asEnumConstant lifts [0, count))
    enum class HyperMode : std::uint8_t { constant = 0, spatial, count };

    double resistivity       = 0;
    double hyper_resistivity = 0.0001;
    HyperMode hyper_mode     = HyperMode::constant;

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"resistivity", self.resistivity},
                          dao::kv{"hyper_resistivity", self.hyper_resistivity},
                          dao::kv{"hyper_mode", self.hyper_mode}};
    }
};

} // namespace plamn::input


template<>
struct mkn::kul::dao::names<plamn::input::Ohm::HyperMode>
{
    static constexpr std::string_view of[] = {"constant", "spatial"};
};

#endif /* PLAMN_INPUT_OHM_HPP */
