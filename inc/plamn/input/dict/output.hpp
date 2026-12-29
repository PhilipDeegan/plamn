#ifndef PLAMN_INPUT_DICT_OUTPUT_HPP
#define PLAMN_INPUT_DICT_OUTPUT_HPP

#include "plamn/input/def.hpp"
#include "plamn/input/diagnostics.hpp"
#include "plamn/input/dict/reader.hpp"
#include "plamn/input/restarts.hpp"

#include "mkn/kul/dao.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <variant>
#include <vector>

// what the simulation writes: simulation/diagnostics, simulation/restarts (input/dict/reader.hpp)
namespace plamn::input::dict
{
// diagnostics/<type>/<type><n>: n from 0 until one is missing, its quantity needed; type (its
//  <type>'s), write_timestamps, flush_every, n_attributes of attribute_<i>_key and _value; then
//  format, filePath, mode (overwrite), fine_dump_lvl_max
Diagnostics diagnostics(Reader& r);

// restarts/{filePath, write_timestamps, elapsed_timestamps, serialized_simulation, loadPath}
Restarts restarts(Reader& r);

inline Diagnostics diagnostics(Reader& r)
{
    std::string const d = simulation + "diagnostics/";
    Diagnostics out;
    for (std::size_t t = 0; t < static_cast<std::size_t>(DiagnosticType::count); ++t)
    {
        auto const type = static_cast<DiagnosticType>(t);
        std::string const name{mkn::kul::dao::names<DiagnosticType>::of[t]};
        for (std::size_t n = 0;; ++n)
        {
            std::string const entry = d + name + "/" + name + std::to_string(n);
            if (!r.find(entry)) // the first index missing: the type's last
                break;
            std::string const at = entry + "/";
            auto const quantity  = r.need<std::string>(at + "quantity");
            if (auto const given = r.maybe<std::string>(at + "type"); given and *given != name)
                input::detail::fail(at + "type " + *given + " under " + name);
            Diagnostic diag{.type = type, .quantity = quantity};
            diag.timestamps
                = r.maybe<std::vector<double>>(at + "write_timestamps").value_or(diag.timestamps);
            diag.flush_every = r.maybe<std::size_t>(at + "flush_every").value_or(diag.flush_every);
            for (std::size_t i = 0, a = r.maybe<std::size_t>(at + "n_attributes").value_or(0);
                 i < a; ++i)
            {
                auto const attribute = at + "attribute_" + std::to_string(i) + "_";
                auto const key       = r.need<std::string>(attribute + "key");
                auto* value          = r.find(attribute + "value");
                if (!value)
                    input::detail::fail(attribute + "value missing");
                if (auto const* number = std::get_if<double>(&value->data))
                    diag.attributes.push_back({.key = key, .value = *number});
                else
                    diag.attributes.push_back(
                        {.key = key, .value = r.need<std::string>(attribute + "value")});
            }
            out.list.push_back(std::move(diag));
        }
    }
    if (auto const format = r.maybe<std::string>(d + "format"))
        mkn::kul::dao::parse(*format, out.format, d + "format");
    out.dir               = r.maybe<std::string>(d + "filePath").value_or(out.dir);
    out.overwrite         = r.maybe<std::string>(d + "mode").value_or("") == "overwrite";
    out.fine_dump_lvl_max = r.maybe<int>(d + "fine_dump_lvl_max").value_or(out.fine_dump_lvl_max);
    return out;
}

inline Restarts restarts(Reader& r)
{
    std::string const p = simulation + "restarts/";
    return {
        .dir = r.maybe<std::string>(p + "filePath").value_or(""),
        .timestamps
        = r.maybe<std::vector<double>>(p + "write_timestamps").value_or(std::vector<double>{}),
        .elapsed
        = r.maybe<std::vector<double>>(p + "elapsed_timestamps").value_or(std::vector<double>{}),
        .serialized = r.maybe<std::string>(p + "serialized_simulation").value_or(""),
        .load_path  = r.maybe<std::string>(p + "loadPath").value_or("")};
}

} // namespace plamn::input::dict

#endif /* PLAMN_INPUT_DICT_OUTPUT_HPP */
