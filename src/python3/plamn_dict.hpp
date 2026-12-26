#ifndef PLAMN_PYTHON3_DICT_HPP
#define PLAMN_PYTHON3_DICT_HPP

// the input dict, owned by a python object (plamn_etc.Dict), and user init functions:
// python callables kept as InitFunction / SpaceTimeFunction, called with zero-copy numpy views of
// the C++ coordinates, their returned arrays copied into C++

#include "plamn/initializer/data_provider.hpp"

#include "damn/core/memory/span.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/span.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;

namespace plamn::python3
{
using initializer::InitFunction;

using CArray  = nb::ndarray<nb::numpy, double const, nb::ndim<1>>;
using InArray = nb::ndarray<double const, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// x as a numpy array over x's memory; x outlives the call
inline CArray view(mkn::kul::Span<double const, damn::core::default_span_size_t> const& x)
{
    nb::capsule owner(x.data(), [](void*) noexcept {});
    return CArray{x.data(), {static_cast<std::size_t>(x.size())}, owner};
}

// what a user function returned, copied into C++ (the GIL held)
inline auto values_of(nb::object const& returned)
{
    auto const values = nb::cast<InArray>(returned);
    return mkn::kul::owned_span<double, damn::core::default_span_size_t>(
        std::vector<double>(values.data(), values.data() + values.shape(0)));
}

// the coordinates as python arguments: numpy views, x[, y[, z]], then t if given
inline nb::tuple arguments(initializer::Coordinates const xyz, std::optional<double> const t = {})
{
    auto const n = xyz.size() + (t ? 1 : 0);
    auto args    = nb::steal<nb::tuple>(PyTuple_New(static_cast<Py_ssize_t>(n)));
    for (std::size_t i = 0; i < xyz.size(); ++i) // PyTuple_SET_ITEM steals the reference
        PyTuple_SET_ITEM(args.ptr(), static_cast<Py_ssize_t>(i),
                         nb::cast(view(xyz[i])).release().ptr());
    if (t)
        PyTuple_SET_ITEM(args.ptr(), static_cast<Py_ssize_t>(n - 1), nb::cast(*t).release().ptr());
    return args;
}

// a free-threaded Python (mkn.py builds with -DNB_FREE_THREADED for one): no GIL to call python
//  callables one at a time, so the initialization calls them from the pools as it calls C++
//  ones, each call attaching its thread (gil_scoped_acquire)
inline constexpr bool free_threaded =
#if defined(NB_FREE_THREADED)
    true;
#else
    false;
#endif

// whether python callables are to be called one at a time, on the calling thread: unless python
//  is free threaded and its GIL off now (a free-threaded python can turn it back on: PYTHON_GIL=1,
//  -Xgil=1, or a module that needs it), where the pools waiting on it run slower than one thread
inline bool gil_on()
{
    if constexpr (!free_threaded)
        return true;
    else
        return nb::cast<bool>(nb::module_::import_("sys").attr("_is_gil_enabled")());
}

// fn shared, not copied: an InitFunction's copies (made on any thread, the pools' too) touch no
//  python reference count; the last owner releases it with its thread attached
inline std::shared_ptr<nb::callable const> shared_callable(nb::callable fn)
{
    return {new nb::callable{std::move(fn)}, [](nb::callable const* f) {
                nb::gil_scoped_acquire gil;
                delete f;
            }};
}

// a python callable f(x[, y[, z]]) as InitFunction: called with as many coordinates as the
//  simulation has dimensions
inline InitFunction init_function(nb::callable fn)
{
    return [fn = shared_callable(std::move(fn))](initializer::Coordinates const xyz) {
        nb::gil_scoped_acquire gil;
        return values_of((*fn)(*arguments(xyz)));
    };
}

// a python callable f(x[, y[, z]], t) as SpaceTimeFunction
inline initializer::SpaceTimeFunction space_time_function(nb::callable fn)
{
    return
        [fn = shared_callable(std::move(fn))](initializer::Coordinates const xyz, double const t) {
            nb::gil_scoped_acquire gil;
            return values_of((*fn)(*arguments(xyz, t)));
        };
}


// the input dict, held by python
struct Dict
{
    initializer::Dict dict;

    template<typename T>
    void add(std::string const& path, T value)
    {
        cppdict::add(path, std::move(value), dict);
    }

    void add_init_function(std::string const& path, nb::callable fn)
    {
        add(path, init_function(std::move(fn)));
    }
    void add_space_time_function(std::string const& path, nb::callable fn)
    {
        add(path, space_time_function(std::move(fn)));
    }

    // the node at path, throws if missing
    initializer::Dict const& at(std::string const& path) const
    {
        initializer::Dict const* node = &dict;
        for (auto const& key : cppdict::detail::split_string(path))
        {
            if (!node->contains(key))
                throw std::runtime_error("plamn Dict: no " + path);
            node = &(*node)[key];
        }
        return *node;
    }

    template<typename T>
    T get(std::string const& path) const
    { // cppdict's to<T>() is non-const only, it does not modify
        return const_cast<initializer::Dict&>(at(path)).template to<T>();
    }

    bool has(std::string const& path) const
    {
        try
        {
            (void)at(path);
            return true;
        }
        catch (std::runtime_error const&)
        {
            return false;
        }
    }

    // calls the init function at path at these coordinates (x[, y[, z]]), for tests
    MKN_KUL_FN_SIG_RET std::vector<double> eval(std::string const& path,
                                                std::vector<std::vector<double>> const& xyz) const
    {
        return values_(get<InitFunction>(path)(coordinates_(xyz)));
    }

    // calls the space time function at path at these coordinates and t, for tests
    MKN_KUL_FN_SIG_RET std::vector<double>
    eval_space_time(std::string const& path, std::vector<std::vector<double>> const& xyz,
                    double const t) const
    {
        return values_(get<initializer::SpaceTimeFunction>(path)(coordinates_(xyz), t));
    }

    // every leaf's full path, sorted
    std::vector<std::string> paths() const
    {
        std::vector<std::string> out;
        auto const walk = [&](auto const& self, initializer::Dict const& node,
                              std::string const& prefix) -> void {
            if (!node.isNode())
            {
                if (!prefix.empty()) // an empty dict is an empty root leaf
                    out.push_back(prefix);
                return;
            }
            for (auto const& [key, child] : std::get<initializer::Dict::node_t>(node.data))
                self(self, *child, prefix.empty() ? key : prefix + "/" + key);
        };
        walk(walk, dict, "");
        return out;
    }

    void clear() { dict = initializer::Dict{}; } // drops held python functions

private:
    static std::vector<initializer::Coordinate>
    coordinates_(std::vector<std::vector<double>> const& xyz)
    {
        std::vector<initializer::Coordinate> out;
        out.reserve(xyz.size());
        for (auto const& x : xyz)
            out.emplace_back(x.data(), x.size());
        return out;
    }
    static std::vector<double> values_(initializer::FunctionResult const& out)
    {
        return {out->data(), out->data() + out->size()};
    }
};

} // namespace plamn::python3

#endif // PLAMN_PYTHON3_DICT_HPP
