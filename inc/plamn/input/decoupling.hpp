#ifndef PLAMN_INPUT_DECOUPLING_HPP
#define PLAMN_INPUT_DECOUPLING_HPP

#include "plamn/input/def.hpp"

#include "damn/core/one_of.hpp"

#include "mkn/kul/dao.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <tuple>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

// a level's cells decoupled from its finer level, chopped apart from the coupled ones
//  (doc/input.md, doc/simulator/decoupling.md)
namespace plamn::input
{

enum class DecouplingMode : std::uint8_t { none, band };

} // namespace plamn::input


template<>
struct mkn::kul::dao::names<plamn::input::DecouplingMode>
{
    static constexpr std::string_view of[] = {"none", "band"};
};


namespace plamn::input
{

// every patch as chopped, none told apart
struct DecouplingNone
{
    static auto fields(auto&) { return std::tuple{}; }
};

// coupled: within band cells of the finer level (coarsened), band < 0: the model's interpolation
//  ghost width + 1; edge: the cells around them where stale in-step ghosts stop
struct DecouplingBand
{
    int band = -1;
    int edge = 0;

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"band", self.band}, dao::kv{"edge", self.edge}};
    }
};

using Decoupling = damn::core::OneOf<DecouplingMode, DecouplingNone, DecouplingBand>;

// band's edge 0 or above
void check(Decoupling const& d);

inline void check(Decoupling const& d)
{
    if (d.mode == DecouplingMode::band and d.get<DecouplingMode::band>().edge < 0)
        detail::fail("decoupling: band/edge 0 or above");
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_DECOUPLING_HPP */
