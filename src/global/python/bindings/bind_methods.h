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
#include "cora/sets/mask.h"
#include "global/python/bindings/bindings.h"

#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace cora::python {

/// How a Python function is stored in a table: name, function, the number of arguments it takes,
/// what it says about itself, replace.
using StoreMethod = std::function<void(const std::string &, const py::function &, std::size_t,
                                       const MethodDoc &, bool)>;

/// The tables that take a method of Python, by operation and argument: "Zonotope.reduce:method".
std::map<std::string, StoreMethod> &method_stores();

// An argument as Python sees it: an array, None, the object pointed to, or the bound class.

inline py::object to_python(const Tensor &t) { return t.defined() ? values(t) : py::none(); }

template <class T>
py::object to_python(const T &x) {
    return py::cast(x);
}

template <class T>
py::object to_python(T *x) {
    return py::cast(x, py::return_value_policy::reference);
}

/// A set whose class is known at run time, as its class.
inline py::object to_python(const sets::Set &S) { return object_of(S); }

inline py::object to_python(const std::vector<sets::Set> &list) {
    py::list out;
    for (const sets::Set &S : list) {
        out.append(object_of(S));
    }
    return std::move(out);
}

template <class T>
py::object to_python(const std::optional<T> &x) {
    return x ? to_python(*x) : py::none();
}

/// The argument that the variant points to.
template <class... T>
py::object to_python(const std::variant<T...> &x) {
    return std::visit([](const auto *value) { return to_python(*value); }, x);
}

/// What a method has to return: R from the value of Python, nothing if it is of another type.
template <class R>
struct FromPython {
    /// The name of the type in the error.
    static std::string name() { return py::str(py::type::of<R>().attr("__name__")); }

    static std::optional<R> get(const py::object &result) {
        // a caster says whether the value is an R; py::cast would raise an error of pybind11
        py::detail::make_caster<R> value;
        if (result.is_none() || !value.load(result, true)) {
            return std::nullopt;
        }
        return py::detail::cast_op<R>(std::move(value));
    }
};

template <>
struct FromPython<double> {
    static std::string name() { return "number"; }

    static std::optional<double> get(const py::object &result) {
        if (!is_number(result) && !py::hasattr(result, "__float__")) {
            return std::nullopt;
        }
        return py::float_(result);
    }
};

/// A whole number.
template <>
struct FromPython<int64_t> {
    static std::string name() { return "int"; }

    static std::optional<int64_t> get(const py::object &result) {
        py::detail::make_caster<int64_t> value;
        if (result.is_none() || !value.load(result, true)) {
            return std::nullopt;
        }
        return py::detail::cast_op<int64_t>(value);
    }
};

/// Two numbers, a lower and an upper one.
template <>
struct FromPython<std::array<double, 2>> {
    static std::string name() { return "pair of numbers"; }

    static std::optional<std::array<double, 2>> get(const py::object &result) {
        py::detail::make_caster<std::array<double, 2>> value;
        if (result.is_none() || !value.load(result, true)) {
            return std::nullopt;
        }
        return py::detail::cast_op<std::array<double, 2>>(value);
    }
};

/// An array, or a number.
template <>
struct FromPython<Tensor> {
    static std::string name() { return "array"; }

    static std::optional<Tensor> get(const py::object &result) {
        if (is_number(result)) {
            return point_of(result, "the result");
        }
        return as_tensor(result);
    }
};

/// Flags: a bool or an array of them.
template <>
struct FromPython<sets::Mask> {
    static std::string name() { return "bool or an array of bools"; }

    static std::optional<sets::Mask> get(const py::object &result) {
        std::optional<Tensor> t = as_tensor(result);
        // a bool of Python or numpy is one flag without an axis
        if (!t && (py::isinstance<py::bool_>(result) || py::hasattr(result, "dtype"))) {
            const py::float_ flag(py::cast<bool>(result) ? 1.0 : 0.0);
            t = point_of(flag, "the result").reshape(Shape{});
        }
        return t ? std::optional(sets::Mask(*t)) : std::nullopt;
    }
};

/// A set of any class.
template <>
struct FromPython<sets::Set> {
    static std::string name() { return "set"; }

    static std::optional<sets::Set> get(const py::object &result) {
        return py::isinstance<sets::ContSet>(result) ? std::optional(set_of(result)) : std::nullopt;
    }
};

/// None stands for the empty value.
template <class T>
struct FromPython<std::optional<T>> {
    static std::string name() { return FromPython<T>::name() + " or None"; }

    static std::optional<std::optional<T>> get(const py::object &result) {
        if (result.is_none()) {
            return std::optional<T>();
        }
        std::optional<T> value = FromPython<T>::get(result);
        return value ? std::optional<std::optional<T>>(std::move(value)) : std::nullopt;
    }
};

/// The Python function as a method R(Args...), called with the first `count` arguments; a result
/// of another type raises Error::wrong_value.
template <class R, class... Args>
std::function<R(Args...)> python_method(const Methods<R(Args...)> & /*table*/,
                                        const std::string &name, const py::function &f,
                                        std::size_t count) {
    return [fn = kept_function(f), name, count](Args... args) -> R {
        py::gil_scoped_acquire gil;
        py::list given;
        ((given.size() < count ? given.append(to_python(args)) : void()), ...);
        const py::object result = (*fn)(*given);
        std::optional<R> value = FromPython<R>::get(result);
        if (!value) {
            CORA_FAIL(Error::wrong_value,
                      "the method '" + name + "' has to return a " + FromPython<R>::name() +
                          ", got " + std::string(py::str(py::type::of(result).attr("__name__"))));
        }
        return std::move(*value);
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

/// The Python function as the method of the name kGiven while the result lives: how an operation
/// gets a function in place of a name.
template <class R, class... Args>
typename Methods<R(Args...)>::Given given_method(const Methods<R(Args...)> &table,
                                                 const py::function &f) {
    const std::string name = python_name(f);
    return {table, name, python_method(table, name, f, python_count(f))};
}

/// Lets Python store methods in the table: cora.register(Zonotope.reduce, "name").
template <class Signature>
void bind_table(Methods<Signature> &table) {
    const StoreMethod store = [&table](const std::string &name, const py::function &f,
                                       std::size_t count, const MethodDoc &doc, bool replace) {
        table.add(name, python_method(table, name, f, count), doc, replace);
    };
    for (const std::string &key : table.keys()) {
        method_stores()[key] = store;
    }
}

} // namespace cora::python

// ---------------------------------------  END OF CODE  ---------------------------------------- //
