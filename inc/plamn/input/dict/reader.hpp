#ifndef PLAMN_INPUT_DICT_READER_HPP
#define PLAMN_INPUT_DICT_READER_HPP

#include "plamn/initializer/data_provider.hpp"

#include "plamn/input/external_field.hpp"
#include "plamn/input/population.hpp"

#include "dict.hpp"
#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// the dict a Python input fills (simulation/grid/nbr_cells/x, simulation/ions/pop0/..., per
//  dimension x, y, z nodes) read into the input's DAOs: a reader per DAO (input/dict/*.hpp),
//  input/from_dict.hpp the whole simulation. Every path read is recorded, so what the schema does
//  not cover yet is known (unread)
namespace plamn::input::dict
{

struct Reader
{
    initializer::Dict const& root;
    bool python = true; // the functions in it are python callables
    std::set<std::string> read{};

    // the dict's leaves never read: what the schema does not cover
    MKN_KUL_FN_SIG_RET std::vector<std::string> unread() const;

    // the leaf at path (from the root), recorded as read; none if missing (cppdict's to<T> is
    //  not const, its const operator[] gives a node it may be called on)
    initializer::Dict* find(std::string const& path);
    template<typename T>
    std::optional<T> maybe(std::string const& path);
    template<typename T>
    T need(std::string const& path);
    // per dimension: path/x[, path/y[, path/z]]; empty if path is missing
    template<typename T>
    std::vector<T> per_dimension(std::string const& path, std::size_t dim);
    Profile profile(std::string const& path);
    TimeProfile time_profile(std::string const& path);
};

// "simulation/": every key's root
inline std::string const simulation = "simulation/";

} // namespace plamn::input::dict


namespace plamn::input::dict
{

inline initializer::Dict* Reader::find(std::string const& path)
{
    initializer::Dict const* at = &root;
    initializer::Dict* node     = nullptr;
    for (auto const& key : cppdict::detail::split_string(path))
    {
        if (!at->contains(key))
            return nullptr;
        node = &(*at)[key];
        at   = node;
    }
    if (node)
        read.insert(path);
    return node;
}

template<typename T>
std::optional<T> Reader::maybe(std::string const& path)
{
    if (auto* node = find(path))
        return node->template to<T>();
    return std::nullopt;
}

template<typename T>
T Reader::need(std::string const& path)
{
    if (auto const v = maybe<T>(path))
        return *v;
    throw std::runtime_error("plamn::input: the dict has no " + path);
}

template<typename T>
std::vector<T> Reader::per_dimension(std::string const& path, std::size_t const dim)
{
    std::vector<T> out;
    for (std::size_t i = 0; i < dim; ++i)
        if (auto const v = maybe<T>(path + "/" + std::string(1, "xyz"[i])))
            out.push_back(*v);
    if (!out.empty() and out.size() != dim)
        throw std::runtime_error("plamn::input: " + path + " not one per dimension");
    return out;
}

inline Profile Reader::profile(std::string const& path)
{
    if (auto const f = maybe<initializer::InitFunction>(path))
        return Profile{*f, python};
    return {};
}

inline TimeProfile Reader::time_profile(std::string const& path)
{
    if (auto const f = maybe<initializer::SpaceTimeFunction>(path))
        return TimeProfile{*f, python};
    return {};
}

inline std::vector<std::string> Reader::unread() const
{
    std::vector<std::string> out;
    auto const walk
        = [&](auto const& self, initializer::Dict const& node, std::string const& path) -> void {
        if (node.isEmpty()) // no value (an empty dict's root): nothing to read
            return;
        if (!node.isNode())
        {
            if (!read.contains(path))
                out.push_back(path);
            return;
        }
        for (auto const& [key, child] : node)
            self(self, *child, path.empty() ? key : path + "/" + key);
    };
    walk(walk, root, "");
    return out;
}

} // namespace plamn::input::dict

#endif /* PLAMN_INPUT_DICT_READER_HPP */
