#ifndef PLAMN_INPUT_DIAGNOSTICS_HPP
#define PLAMN_INPUT_DIAGNOSTICS_HPP

#include "plamn/input/def.hpp"

#include "mkn/kul/dao.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

namespace plamn::input
{
// pyphare's diagnostic types plamn writes (particle: phareh5 only)
enum class DiagnosticType : std::uint8_t { electromag, fluid, mhd, particle, count };
// the file format: pyphare's phareh5 or pharevtkhdf
enum class DiagnosticFormat : std::uint8_t { phareh5, pharevtkhdf, count };
} // namespace plamn::input

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

template<>
struct mkn::kul::dao::names<plamn::input::DiagnosticType>
{
    static constexpr std::string_view of[] = {"electromag", "fluid", "mhd", "particle"};
};
template<>
struct mkn::kul::dao::names<plamn::input::DiagnosticFormat>
{
    static constexpr std::string_view of[] = {"phareh5", "pharevtkhdf"};
};

// the diagnostics (doc/input.md): what is written, when, where
namespace plamn::input
{

// a file attribute (phareh5's /py_attrs): a string, or a number (pyphare's heat_capacity_ratio)
struct DiagnosticAttribute
{
    std::string key{};
    std::variant<std::string, double> value{};

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"key", self.key, dao::required}, dao::kv{"value", self.value}};
    }
};

// quantity: pyphare's (/EM_B, /ions/density, ...); timestamps: the simulation times it is
//  written at; flush_every: its file closed every flush_every dumps, 0: never
struct Diagnostic
{
    DiagnosticType type = DiagnosticType::electromag;
    std::string quantity{};
    std::vector<double> timestamps{};
    std::size_t flush_every = 1;
    std::vector<DiagnosticAttribute> attributes{};

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"type", self.type, dao::required},
                          dao::kv{"quantity", self.quantity, dao::required},
                          dao::kv{"timestamps", self.timestamps},
                          dao::kv{"flush_every", self.flush_every},
                          dao::kv{"attributes", self.attributes}};
    }
};

// dir: where the files go; overwrite: an existing file truncated at its first dump, else
//  appended to; fine_dump_lvl_max: levels 1 to it dumped at their substeps too, 0: none
struct Diagnostics
{
    DiagnosticFormat format = DiagnosticFormat::phareh5;
    std::string dir         = "phare_output";
    bool overwrite          = false;
    int fine_dump_lvl_max   = 0;
    std::vector<Diagnostic> list{};

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"format", self.format}, dao::kv{"dir", self.dir},
                          dao::kv{"overwrite", self.overwrite},
                          dao::kv{"fine_dump_lvl_max", self.fine_dump_lvl_max},
                          dao::kv{"list", self.list}};
    }
};

// a known format and type, a quantity each, timestamps finite and not negative, a dir when any
void check(Diagnostics const& diagnostics);

inline void check(Diagnostics const& diagnostics)
{
    if (diagnostics.format >= DiagnosticFormat::count)
        detail::fail("diagnostics: unknown format");
    if (!diagnostics.list.empty() and diagnostics.dir.empty())
        detail::fail("diagnostics: a dir to write them in");
    for (auto const& d : diagnostics.list)
    {
        if (d.type >= DiagnosticType::count)
            detail::fail("diagnostics: unknown type");
        if (d.quantity.empty())
            detail::fail("diagnostics: a quantity each");
        for (auto const t : d.timestamps)
            if (!std::isfinite(t) or t < 0)
                detail::fail("diagnostics: " + d.quantity + " timestamps finite and 0 or above");
    }
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_DIAGNOSTICS_HPP */
