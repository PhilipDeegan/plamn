#ifndef PLAMN_INPUT_REGRID_HPP
#define PLAMN_INPUT_REGRID_HPP

#include "plamn/input/def.hpp"

#include "mkn/kul/dao.hpp"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

// how the hierarchy regrids with tagging (doc/input.md): beside damn's input::Amr
namespace plamn::input::regrid
{

// Regrid::Mode: declared ahead, its names before Regrid's fields need them
enum class Mode : std::uint8_t { normal, high, automatic };

} // namespace plamn::input::regrid


template<>
struct mkn::kul::dao::names<plamn::input::regrid::Mode>
{
    static constexpr std::string_view of[] = {"normal", "high", "auto"};
};


namespace plamn::input
{

// mode: when levels are regridded, normal (plamn's), high (SAMRAI's) or auto (high's points, only
//  where the tags ask for another hierarchy): doc/simulator/simulator.md;
//  pretag: every level's boxes from the fields alone at initialization, before any particle;
//  hybrid_denoise, mhd_denoise: a model's levels keep a tag only with this many tags in its 3^dim
//  block (none: 2, 4 or 7 by dimension on hybrid levels, 0, off, on MHD's)
struct Regrid
{
    using Mode = regrid::Mode;

    Mode mode   = Mode::normal;
    bool pretag = false;
    std::optional<int> hybrid_denoise{}, mhd_denoise{};

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"mode", self.mode}, dao::kv{"pretag", self.pretag},
                          dao::kv{"hybrid_denoise", self.hybrid_denoise},
                          dao::kv{"mhd_denoise", self.mhd_denoise}};
    }
};

// regrid checked: each denoise in [0, 3^dim]
void check(Regrid const& regrid, std::size_t dim);

inline void check(Regrid const& regrid, std::size_t const dim)
{
    int block = 1;
    for (std::size_t i = 0; i < dim; ++i)
        block *= 3;
    for (auto const& denoise : {regrid.hybrid_denoise, regrid.mhd_denoise})
        if (denoise and (*denoise < 0 or *denoise > block))
            detail::fail("AMR: denoise in [0, 3^dim]");
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_REGRID_HPP */
