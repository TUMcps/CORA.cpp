// bind_methods - a method written in Python for a table of methods (cora/global/methods.h)
//
// See also: bindings/bindings.h, cora/_register.py

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/methods.h"
#include "global/python/bindings/bindings.h"

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

namespace cora::python {

/// How a Python function is stored in a table: name, function, the number of arguments it takes,
/// what it says about itself, replace.
using StoreMethod = std::function<void(const std::string &, const py::function &, std::size_t,
                                       const MethodDoc &, bool)>;

/// The tables that take a method of Python, by operation and argument: "Zonotope.reduce:method".
std::map<std::string, StoreMethod> &method_stores();

/// The Python function as a method R(Args...), called with the first `count` arguments; a result
/// of another type raises Error::wrong_value.
template <class R, class... Args>
std::function<R(Args...)> python_method(const Methods<R(Args...)> & /*table*/,
                                        const std::string &name, const py::function &f,
                                        std::size_t count) {
    return [fn = kept_function(f), name, count](Args... args) -> R {
        py::gil_scoped_acquire gil;
        py::list given;
        ((given.size() < count ? given.append(py::cast(args)) : void()), ...);
        const py::object result = (*fn)(*given);
        // a caster says whether the value is an R; py::cast would raise an error of pybind11
        py::detail::make_caster<R> value;
        if (result.is_none() || !value.load(result, true)) {
            CORA_FAIL(Error::wrong_value,
                      "the method '" + name + "' has to return a " +
                          std::string(py::str(py::type::of<R>().attr("__name__"))) + ", got " +
                          std::string(py::str(py::type::of(result).attr("__name__"))));
        }
        return py::detail::cast_op<R>(std::move(value));
    };
}

/// How many arguments a Python function takes by position.
std::size_t python_count(const py::function &f);

/// The name of a Python function in the errors.
std::string python_name(const py::function &f);

/// Calls a Python function that is given in place of a name: Z.reduce(my_box, 2).
template <class R, class... Args>
R call_python_method(const Methods<R(Args...)> &table, const py::function &f,
                     std::type_identity_t<Args>... args) {
    const std::string name = python_name(f);
    return table.call_own(name, python_method(table, name, f, python_count(f)), args...);
}

/// Lets Python store methods in the table: cora.register(Zonotope.reduce, "name").
template <class Signature>
void bind_table(Methods<Signature> &table) {
    method_stores()[table.owner().name() + ":" + table.argument()] =
        [&table](const std::string &name, const py::function &f, std::size_t count,
                 const MethodDoc &doc, bool replace) {
            table.add(name, python_method(table, name, f, count), doc, replace);
        };
}

} // namespace cora::python

// ---------------------------------------  END OF CODE  ---------------------------------------- //
