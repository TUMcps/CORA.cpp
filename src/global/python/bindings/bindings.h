// bindings - what the binding files of the Python package share: includes, helpers, binders
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       01-October-2026
// Last update:   31-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA.cpp only: the Python package has no CORA counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

// IWYU pragma: begin_exports
#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/algorithms/set_operations.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/falsify.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/dynamics/linear_arx/linear_arx.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys/krylov_subspace.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/oracle/empty_set.h"
#include "cora/global/oracle/interval_matrix.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/plot/plot.h"
#include "cora/global/registry.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/threads.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/train.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/empty_mask.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/convert.h"
#include "global/python/docstrings.h"
#ifdef CORACPP_TORCH // NOLINT(backend): the losses and custom passes exist only with libtorch
#include "cora/nn/train/custom_backward.h"
#include "cora/nn/train/loss.h"
#endif
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <dictobject.h>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <object.h>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>
// IWYU pragma: end_exports
namespace py = pybind11;

namespace cora::python {

/// The shape of the elements of a set, (3, 32, 32); None for vectors.
using ElemShape = std::optional<std::vector<int64_t>>;

/// The set with elements of the shape, for `with_elem_shape`.
template <class S>
S elem_shaped(const S &set, const std::vector<int64_t> &shape) {
    // () means vectors: all entries along one axis
    if constexpr (requires { set.elem_shape(); }) {
        if (shape.empty() && set.elem_rank() == 2) {
            return cora::sets::with_tensor_shape(set, {set.elem_shape().numel()});
        }
    }
    return cora::sets::with_tensor_shape(set, shape);
}

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

/// A C++ scope as a Python context manager: entered by `with`, left at its end.
template <class Scope, class Arg>
struct PyScope {
    Arg arg;
    std::optional<Scope> scope;
};

template <class Scope, class Arg>
inline void bind_scope(py::module_ &m, const char *name, const char *doc) {
    using S = PyScope<Scope, Arg>;
    py::class_<S>(m, name, doc)
        .def(py::init([](Arg arg) { return new S{std::move(arg), std::nullopt}; }))
        .def(
            "__enter__",
            [](S &s) -> S & {
                s.scope.emplace(s.arg);
                return s;
            },
            py::return_value_policy::reference)
        .def("__exit__", [](S &s, const py::args &) { s.scope.reset(); });
}

/// A polygon as an (k, 2) array.
inline py::array_t<double> polygon_array(const Outline &polygon) {
    py::array_t<double> out({static_cast<py::ssize_t>(polygon.size()), py::ssize_t(2)});
    auto view = out.mutable_unchecked<2>();
    for (std::size_t i = 0; i < polygon.size(); ++i) {
        view(i, 0) = polygon[i][0];
        view(i, 1) = polygon[i][1];
    }
    return out;
}

/// The points of space as an (k, 3) array.
inline py::array_t<double> points3_array(const std::vector<Point3> &points) {
    py::array_t<double> out({static_cast<py::ssize_t>(points.size()), py::ssize_t(3)});
    auto view = out.mutable_unchecked<2>();
    for (std::size_t i = 0; i < points.size(); ++i) {
        for (py::ssize_t k = 0; k < 3; ++k) {
            view(i, k) = points[i][static_cast<std::size_t>(k)];
        }
    }
    return out;
}

/// Whether o is a plain number.
inline bool is_number(const py::handle &o) {
    return py::isinstance<py::float_>(o) || py::isinstance<py::int_>(o);
}

/// The empty members of a set of the batch shape `batch` as a numpy bool array of that shape.
inline py::array_t<bool> empty_mask_array(const sets::EmptyMask &mask, const Shape &batch) {
    const std::vector<uint8_t> f = mask.flags(batch);
    py::array_t<bool> a(std::vector<py::ssize_t>(batch.begin(), batch.end()));
    std::copy(f.begin(), f.end(), a.mutable_data());
    return a;
}

/// An optional point argument (n): None stays empty, a number is a point of one coordinate (one
/// value for all).
inline std::optional<Tensor> optional_point(const py::object &o, const char *what) {
    if (o.is_none()) {
        return std::nullopt;
    }
    return point_of(o, what);
}

inline py::object not_implemented() {
    return py::reinterpret_borrow<py::object>(Py_NotImplemented);
}

/// A set, or points as the interval [p, p], as the operand of a whole space (defined below).
inline sets::Set operand_set(const py::object &o);

/// The matrices of a Python list of arrays, for quad_map.
inline std::vector<Tensor> matrix_list_of(const py::list &Q) {
    std::vector<Tensor> out;
    for (const py::handle &M : Q) {
        out.push_back(tensor_of(M, "a matrix of Q"));
    }
    return out;
}

/// A Python number or array as the operand of an interval: a number is one entry, else as it is.
inline Tensor operand(const sets::Interval &I, const py::object &o, const char *what) {
    if (is_number(o)) {
        return I.inf().full_like({1}, py::cast<double>(o));
    }
    return point_of(o, what);
}

/// A set, or points as the interval [p, p], as the operand of a whole space.
inline sets::Set operand_set(const py::object &o) {
    if (py::isinstance<sets::ContSet>(o)) {
        return set_of(o);
    }
    const Tensor p = point_of(o, "the point");
    return sets::Set(sets::Interval(p, p));
}

/// The matrices of a cubic map T[i][k] from Python: a list of rows, each a list of arrays.
inline std::vector<std::vector<Tensor>> matrices_of(const py::list &T) {
    std::vector<std::vector<Tensor>> out;
    for (const py::handle &row : T) {
        out.emplace_back();
        for (const py::handle &M : py::reinterpret_borrow<py::sequence>(row)) {
            out.back().push_back(tensor_of(M, "a matrix of T"));
        }
    }
    return out;
}

using Indices = std::vector<std::vector<int64_t>>;

/// The exponent matrix E (p, h) of Python, as one column of p exponents per generator.
inline sets::Exponents exponents_from_python(const py::object &E, std::size_t generators) {
    if (E.is_none()) {
        // CORA's default: the identity, a factor per generator
        sets::Exponents out(generators, std::vector<int>(generators, 0));
        for (std::size_t j = 0; j < generators; ++j) {
            out[j][j] = 1;
        }
        return out;
    }
    const py::object rows = py::hasattr(E, "tolist") ? E.attr("tolist")() : py::object(E);
    const auto matrix = py::cast<std::vector<std::vector<int64_t>>>(rows);
    sets::Exponents out(generators);
    for (std::size_t j = 0; j < generators; ++j) {
        for (const auto &row : matrix) {
            if (row.size() != generators) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          "E needs one column per generator of G");
            }
            out[j].push_back(int(row[j]));
        }
    }
    return out;
}

/// The tensor of an optional generator matrix: none is a matrix without columns.
inline Tensor generators_from_python(const py::object &G, const Tensor &c, const char *what) {
    // a missing matrix has no row and the dimension of the center (n)
    return G.is_none() ? c.zeros_like({0, c.shape().back()}) : tensor_of(G, what);
}

/// The algorithm name kwargs give (popped from it), else `fallback`.
inline std::string pop_alg(py::dict &kwargs, const std::string &fallback) {
    if (!kwargs.contains("alg")) {
        return fallback;
    }
    const std::string name = py::cast<std::string>(kwargs["alg"]);
    PyDict_DelItemString(kwargs.ptr(), "alg");
    return name;
}

/// The owner of system.operation in the registry of the algorithms; raises if it has none.
inline Owner algorithm_owner(const std::string &system, const std::string &operation) {
    for (const Owner &owner : dynamics::algorithm_registry().owners()) {
        if (owner.class_name == system && owner.operation == operation) {
            return owner;
        }
    }
    CORA_FAIL(Error::wrong_value, system + "." + operation + " takes no alg by name");
}

/// The default algorithm of an owner: the first one the library registered.
inline std::string default_algorithm(const Owner &owner) {
    return dynamics::algorithm_registry().names(owner).front();
}

/// The keyword `key` of an operation, which must be given.
inline py::object required(const py::kwargs &kwargs, const char *key) {
    if (!kwargs.contains(key)) {
        CORA_FAIL(Error::wrong_value, std::string("the keyword '") + key + "' is missing");
    }
    return kwargs[key];
}

/// The keyword num_samples of simulate_random; default: 10 runs.
inline int64_t samples_of(const py::kwargs &kwargs) {
    return kwargs.contains("num_samples") ? py::cast<int64_t>(kwargs["num_samples"]) : 10;
}

/// The specifications in the keyword `key`: a list of them, or one alone.
inline std::vector<specification::Specification> specifications_of(const py::kwargs &kwargs,
                                                                   const char *key) {
    const py::object given = required(kwargs, key);
    if (py::isinstance<specification::Specification>(given)) {
        return {py::cast<specification::Specification>(given)};
    }
    try {
        return py::cast<std::vector<specification::Specification>>(given);
    } catch (const py::cast_error &) {
        CORA_FAIL(Error::wrong_value, std::string("the keyword '") + key +
                                          "' takes a Specification or a list of them, as in "
                                          "Specification.safe_set(polytope), got " +
                                          std::string(py::repr(given)));
    }
}

/// S with the fields given in kwargs (the keys used removed), as fill, but a value of the wrong
/// type raises Error::wrong_value naming `where` and the field instead of pybind's TypeError.
template <class S>
S fill_checked(S s, py::dict &kwargs) {
    std::apply(
        [&](const auto &...f) {
            // each field given: converted, or refused with CORA's error that names it
            (([&] {
                 if (!kwargs.contains(f.name)) {
                     return;
                 }
                 using T = std::decay_t<decltype(s.*(f.member))>;
                 try {
                     s.*(f.member) = value_of<T>(kwargs[f.name], f.name);
                 } catch (const py::cast_error &) {
                     const std::string type = cora::detail::type_name<T>();
                     const std::string got = py::repr(kwargs[f.name]);
                     const std::string article = type == "int" ? "an " : "a ";
                     CORA_FAIL(Error::wrong_value,
                               f.name + (type == "object"
                                             ? " cannot be " + got
                                             : " must be " + article + type + ", got " + got));
                 }
                 PyDict_DelItemString(kwargs.ptr(), f.name);
             }()),
             ...);
        },
        S::fields());
    return s;
}

/// The keys of `kwargs` that are fields of S.
template <class S>
std::vector<std::string> fields_given(const py::dict &kwargs) {
    std::vector<std::string> out;
    for (const std::string &f : field_names<S>()) {
        if (kwargs.contains(f.c_str())) {
            out.push_back(f);
        }
    }
    return out;
}

/// The problem object that Python holds for the problem P: the ReachProblem, also for the problem
/// of simulate_random (initial set of any class), which it converts to.
template <class P>
struct PythonProblem {
    /// The type of the Python object.
    using type = P;
};
template <>
struct PythonProblem<dynamics::ReachProblem<sets::Set>> {
    /// The type of the Python object.
    using type = dynamics::ReachProblem<>;
};

/// The name of the Python class of the problem P, as the messages write it.
template <class P>
std::string problem_class() {
    const py::handle type =
        py::detail::get_type_handle(typeid(typename PythonProblem<P>::type), false);
    return type ? std::string(py::str(type.attr("__name__"))) : std::string("the problem");
}

/// The problem of a call: a P or a dict as the first positional argument, or the keywords (one
/// positional argument that is neither is the first field of P). Keywords of the problem next to
/// a problem object are refused: they belong into it. The keys used are removed from `rest`.
template <class P>
P problem_of_call(const py::args &args, py::dict &rest) {
    const char *first = std::get<0>(P::fields()).name;
    using Object = typename PythonProblem<P>::type;
    const bool given =
        !args.empty() && (py::isinstance<Object>(args[0]) || py::isinstance<py::dict>(args[0]));
    // a problem object or dict: no field of the problem next to it
    if (given) {
        const std::vector<std::string> twice = fields_given<P>(rest);
        if (!twice.empty()) {
            CORA_FAIL(Error::wrong_value, twice.front() +
                                              " belongs into the problem: " + problem_class<P>() +
                                              "(..., " + twice.front() + "=...), not next to it");
        }
        if (py::isinstance<Object>(args[0])) {
            const P problem = py::cast<Object>(args[0]);
            return problem;
        }
        py::dict d;
        for (const auto &item : py::reinterpret_borrow<py::dict>(args[0])) {
            d[item.first] = item.second;
        }
        const P problem = fill_checked(P{}, d);
        refuse_leftovers(d, field_names<P>());
        return problem;
    }
    // else the keywords, with the first field positional if given
    if (!args.empty()) {
        if (rest.contains(first)) {
            CORA_FAIL(Error::wrong_value, std::string(first) + " is given twice");
        }
        rest[first] = args[0];
    }
    return fill_checked(P{}, rest);
}

/// The struct of the variant V that `alg` is an instance of, as V; none if it is none of them.
template <class V, std::size_t I = 0>
std::optional<V> variant_of_object(const py::handle &alg) {
    if constexpr (I == std::variant_size_v<V>) {
        return std::nullopt;
    } else {
        using A = std::variant_alternative_t<I, V>;
        if (py::isinstance<A>(alg)) {
            return V(py::cast<A>(alg));
        }
        return variant_of_object<V, I + 1>(alg);
    }
}

/// Refuses keywords left next to an algorithm object: an option of it belongs into the object,
/// anything else is unknown (with the closest name).
inline void refuse_next_to_object(const py::dict &rest, const std::string &label,
                                  const std::vector<std::string> &options,
                                  const std::vector<std::string> &known) {
    for (const auto &item : rest) {
        const std::string key = py::cast<std::string>(item.first);
        if (std::find(options.begin(), options.end(), key) != options.end()) {
            CORA_FAIL(Error::wrong_value, key + " belongs into the algorithm: " + label + "(..., " +
                                              key + "=...), not next to it");
        }
        refuse_leftovers(rest, known);
    }
}

/// The algorithm argument of a call: the second positional argument or the keyword alg (not
/// both); none if neither is given. A third positional argument, the dict of the options, merges
/// into `rest` and needs a name before it; a key given twice is refused.
inline py::object algorithm_argument(const py::args &args, py::dict &rest) {
    // 1. the second positional argument or alg=
    if (args.size() > 3) {
        CORA_FAIL(Error::wrong_value, "at most the problem, the algorithm and the dict "
                                      "of its options are positional");
    }
    if (args.size() >= 2 && rest.contains("alg")) {
        CORA_FAIL(Error::wrong_value, "the algorithm is given twice, as the second "
                                      "argument and as alg=");
    }
    py::object alg = args.size() >= 2       ? py::object(args[1])
                     : rest.contains("alg") ? py::object(rest["alg"])
                                            : py::object(py::none());
    if (rest.contains("alg")) {
        PyDict_DelItemString(rest.ptr(), "alg");
    }
    // 2. the dict of the options, after a name only, each key once
    if (args.size() == 3) {
        if (!py::isinstance<py::str>(alg) || !py::isinstance<py::dict>(args[2])) {
            CORA_FAIL(Error::wrong_value, "a dict of options follows the name of an "
                                          "algorithm: (problem, \"name\", {...})");
        }
        for (const auto &item : py::reinterpret_borrow<py::dict>(args[2])) {
            if (rest.contains(item.first)) {
                CORA_FAIL(Error::wrong_value,
                          py::cast<std::string>(item.first) +
                              " is given twice, in the dict of the options and as a keyword");
            }
            rest[item.first] = item.second;
        }
    }
    return alg;
}

/// sys.op(problem, alg, options) from Python in any form: the problem P, the algorithm a name, an
/// object of cora.dynamics.alg (variant V) or one's own with options; `extra` are the caller's
/// keywords.
template <class P, class V, class Run>
inline py::object run_with_kwargs(const py::object &self, const char *operation,
                                  const py::args &args, const py::kwargs &kwargs,
                                  const std::vector<std::string> &extra, Run run,
                                  const std::function<void(const P &)> &validate = {}) {
    const std::string system_name = py::str(py::type::of(self).attr("__name__"));
    const Owner owner = algorithm_owner(system_name, operation);
    const std::string where = owner.name();
    const cora::detail::NamedCall call(where.c_str()); // the messages name the Python call
    py::dict rest; // a copy without the caller's keywords: the keys used are removed
    for (const auto &item : kwargs) {
        const std::string key = py::cast<std::string>(item.first);
        if (std::find(extra.begin(), extra.end(), key) == extra.end()) {
            rest[item.first] = item.second;
        }
    }
    const py::object alg = algorithm_argument(args, rest);
    const P problem = problem_of_call<P>(args, rest);
    // an object of cora.dynamics.alg: no option next to it
    if (!alg.is_none() && !py::isinstance<py::str>(alg)) {
        if (std::optional<V> chosen = variant_of_object<V>(alg)) {
            std::vector<std::string> options =
                algorithm_fields<V>(std::make_index_sequence<std::variant_size_v<V>>());
            refuse_next_to_object(rest,
                                  "alg." + std::string(py::str(py::type::of(alg).attr("__name__"))),
                                  options, field_names<P>());
            return run(problem, *chosen);
        }
        // one's own Python algorithm with its options: it belongs to this operation
        if (!py::hasattr(alg, "_cora_owner")) {
            std::string names;
            for (const std::string &n : dynamics::algorithm_registry().names(owner)) {
                names += (names.empty() ? "'" : ", '") + n + "'";
            }
            CORA_FAIL(Error::wrong_value,
                      std::string(py::str(py::repr(alg))) + " is no algorithm of " + where +
                          "; use a name (" + names +
                          "), an object of cora.dynamics.alg or an algorithm of one's own");
        }
        if (py::cast<std::string>(alg.attr("_cora_owner")) != where) {
            CORA_FAIL(Error::wrong_value,
                      "the algorithm '" + py::cast<std::string>(alg.attr("name")) + "' is one of " +
                          py::cast<std::string>(alg.attr("_cora_owner")));
        }
        refuse_next_to_object(rest, py::cast<std::string>(alg.attr("name")),
                              py::cast<std::vector<std::string>>(alg.attr("_cora_options")),
                              field_names<P>());
        if (validate) {
            validate(problem);
        }
        return alg.attr("_cora_run")(self, py::cast(problem));
    }
    const std::string name = alg.is_none() ? default_algorithm(owner) : py::cast<std::string>(alg);
    // the entry of the name: an unknown one raises with the names of the registry
    const dynamics::AlgorithmEntry entry = dynamics::algorithm_registry().find(owner, name);
    if (entry.script != nullptr) {
        // an algorithm of Python: the same problem checks, then the function with the keywords
        if (!validate) {
            CORA_FAIL(Error::wrong_value, "an alg of Python cannot run here");
        }
        validate(problem);
        const auto &function = *static_cast<const py::object *>(entry.script.get());
        return function(self, py::cast(problem), **rest);
    }
    std::optional<V> chosen = algorithm<V>(name, rest);
    if (!chosen) {
        CORA_FAIL(Error::wrong_value,
                  "the alg '" + name + "' is registered in C++ only; choose it from C++");
    }
    // the problem, this algorithm's options and the caller's keywords are known
    std::vector<std::string> known = field_names<P>();
    std::visit(
        [&](const auto &a) {
            for (const std::string &f : field_names<std::decay_t<decltype(a)>>()) {
                known.push_back(f);
            }
        },
        *chosen);
    for (const std::string &k : extra) {
        known.push_back(k);
    }
    known.emplace_back("alg");
    const std::vector<std::string> others =
        algorithm_fields<V>(std::make_index_sequence<std::variant_size_v<V>>());
    refuse_leftovers(rest, known, others, name);
    return run(problem, *chosen);
}

/// simulate_random of a system: run_with_kwargs with num_samples (default 10) and rng (optional,
/// None: a fresh Rng(kSeed)) as the caller's own keywords; run gets both.
template <class V, class Run>
inline py::object run_simulate_random(const py::object &self, const py::args &args,
                                      const py::kwargs &kwargs, Run run) {
    const int64_t num_samples = samples_of(kwargs);
    const py::object rng_arg = kwargs.contains("rng") ? py::object(kwargs["rng"]) : py::none();
    cora::Rng *rng = rng_arg.is_none() ? nullptr : &py::cast<cora::Rng &>(rng_arg);
    return run_with_kwargs<dynamics::ReachProblem<sets::Set>, V>(
        self, "simulate_random", args, kwargs, {"num_samples", "rng"},
        [&](const dynamics::ReachProblem<sets::Set> &p, const V &a) {
            return run(p, a, num_samples, rng);
        });
}

/// The problem of a call without an algorithm, from an object, a dict or the keywords; `extra` are
/// keywords of the caller.
template <class P>
P problem_alone(const py::args &args, const py::kwargs &kwargs,
                const std::vector<std::string> &extra = {}) {
    py::dict rest;
    for (const auto &item : kwargs) {
        if (std::find(extra.begin(), extra.end(), py::cast<std::string>(item.first)) ==
            extra.end()) {
            rest[item.first] = item.second;
        }
    }
    const P problem = problem_of_call<P>(args, rest);
    std::vector<std::string> known = field_names<P>();
    known.insert(known.end(), extra.begin(), extra.end());
    refuse_leftovers(rest, known);
    return problem;
}

/// simulate of a system with parameters, which takes no algorithm.
template <class Sys>
dynamics::Trajectory simulate_parametric(const Sys &sys, const py::args &args,
                                         const py::kwargs &kwargs) {
    return sys.simulate(problem_alone<dynamics::SimulationProblem>(args, kwargs));
}

/// simulate_random of a system with parameters, which takes no algorithm.
template <class Sys>
dynamics::Trajectory simulate_random_parametric(const Sys &sys, const py::args &args,
                                                const py::kwargs &kwargs) {
    const auto problem =
        problem_alone<dynamics::ReachProblem<sets::Set>>(args, kwargs, {"num_samples", "rng"});
    const int64_t num_samples = samples_of(kwargs);
    if (kwargs.contains("rng") && !kwargs["rng"].is_none()) {
        return sys.simulate_random(problem, num_samples, py::cast<cora::Rng &>(kwargs["rng"]));
    }
    return sys.simulate_random(problem, num_samples);
}

/// The initial set of a call of reach (none if it has none): the initial_set of a problem object
/// or dict as the first argument, the first argument itself, or the keyword initial_set.
inline py::object initial_set_argument(const py::args &args, const py::kwargs &kwargs) {
    if (!args.empty()) {
        const py::object first = args[0];
        if (py::isinstance<py::dict>(first)) {
            const auto d = py::reinterpret_borrow<py::dict>(first);
            return d.contains("initial_set") ? py::object(d["initial_set"]) : py::none();
        }
        if (!py::isinstance<sets::ContSet>(first) && py::hasattr(first, "initial_set")) {
            return first.attr("initial_set");
        }
        return first;
    }
    return kwargs.contains("initial_set") ? py::object(kwargs["initial_set"]) : py::none();
}

/// Refuses an algorithm of V (the zonotope's) that is none of VPoly for a polynomial zonotope:
/// alg, a name or an object, propagates zonotopes only.
template <class V, class VPoly>
void refuse_zonotope_only(const py::args &args, const py::kwargs &kwargs) {
    const py::object alg = args.size() >= 2         ? py::object(args[1])
                           : kwargs.contains("alg") ? py::object(kwargs["alg"])
                                                    : py::object(py::none());
    const std::vector<std::string> all = algorithm_names<V>(), poly = algorithm_names<VPoly>();
    std::string name;
    if (py::isinstance<py::str>(alg)) {
        name = py::cast<std::string>(alg);
    } else if (!alg.is_none() && variant_of_object<V>(alg) && !variant_of_object<VPoly>(alg)) {
        std::visit([&](const auto &a) { name = std::decay_t<decltype(a)>::name; },
                   *variant_of_object<V>(alg));
    }
    const auto in = [](const std::vector<std::string> &list, const std::string &n) {
        return std::find(list.begin(), list.end(), n) != list.end();
    };
    if (in(all, name) && !in(poly, name)) {
        std::string names;
        for (const std::string &n : poly) {
            names += (names.empty() ? "'" : ", '") + n + "'";
        }
        CORA_FAIL(Error::not_supported, "the alg '" + name +
                                            "' propagates zonotopes only; a PolyZonotope runs " +
                                            names + ", or convert it: Zonotope(X0)");
    }
}

/// reach of a system that keeps the class of its initial set, looked at once: ReachProblem<> and V
/// for a zonotope, ReachProblem<PolyZonotope> and VPoly for a polynomial zonotope; any other class
/// is refused with the operation it lacks. `run` and `validate` (or nullptr) take either.
template <class Ops, class V, class VPoly, class Run, class Validate = std::nullptr_t>
py::object run_reach_by_set(const py::object &self, const std::string &what, const py::args &args,
                            const py::kwargs &kwargs, Run run, Validate validate = nullptr) {
    // 1. the run with the problem of the class C
    const auto run_as = [&]<class C, class W>() -> py::object {
        using P = dynamics::ReachProblem<C>;
        std::function<void(const P &)> check;
        if constexpr (!std::is_null_pointer_v<Validate>) {
            check = [&](const P &p) { validate(p); };
        }
        return run_with_kwargs<P, W>(
            self, "reach", args, kwargs, {}, [&](const P &p, const W &a) { return run(p, a); },
            check);
    };
    // 2. no initial set or a zonotope: the zonotope's call (which refuses a missing set)
    const std::string where =
        algorithm_owner(py::str(py::type::of(self).attr("__name__")), "reach").name();
    const cora::detail::NamedCall call(where.c_str()); // the messages name the Python call
    const py::object X0 = initial_set_argument(args, kwargs);
    if (X0.is_none() || py::isinstance<sets::Zonotope>(X0)) {
        return run_as.template operator()<sets::Zonotope, V>();
    }
    // 3. else the class of the set, once
    return dynamics::alg::dispatch_set<Ops, sets::Zonotope, sets::PolyZonotope>(
        set_of(X0), what, [&](const auto &set) -> py::object {
            using C = std::decay_t<decltype(set)>;
            if constexpr (std::is_same_v<C, sets::Zonotope>) {
                return run_as.template operator()<sets::Zonotope, V>();
            } else {
                refuse_zonotope_only<V, VPoly>(args, kwargs);
                return run_as.template operator()<sets::PolyZonotope, VPoly>();
            }
        });
}

/// The algorithm of the variant named `name`, filled from kwargs; refuses what is left over.
template <class Variant>
inline Variant step_algorithm(const std::string &name, py::dict kwargs) {
    const std::optional<Variant> a = algorithm<Variant>(name, kwargs);
    if (!a) {
        CORA_FAIL(Error::wrong_value, unknown_algorithm(name, algorithm_names<Variant>()));
    }
    std::vector<std::string> known;
    std::visit([&](const auto &alg) { known = field_names<std::decay_t<decltype(alg)>>(); }, *a);
    const std::vector<std::string> others =
        algorithm_fields<Variant>(std::make_index_sequence<std::variant_size_v<Variant>>());
    refuse_leftovers(kwargs, known, others, name);
    return *a;
}

/// An optional array from Python: None, or a point as point_of reads it.
inline std::optional<Tensor> optional_array(const py::object &o, const char *what) {
    if (o.is_none()) {
        return std::nullopt;
    }
    return point_of(o, what);
}

/// An optional array to Python: None, or the array of its backend.
inline py::object optional_values(const std::optional<Tensor> &t) {
    return t ? values(*t) : py::object(py::none());
}

/// The problem of observe, from keywords.
inline dynamics::ObserveProblem observe_problem(const py::object &initial_set,
                                                const py::object &measurements,
                                                const py::object &disturbance_set,
                                                const py::object &noise_set,
                                                const py::object &input) {
    const auto optional_set = [](const py::object &o) {
        return o.is_none() ? std::optional<sets::Set>() : std::optional<sets::Set>(set_of(o));
    };
    return {optional_set(initial_set), optional_set(disturbance_set), optional_set(noise_set),
            optional_array(measurements, "measurements"), optional_array(input, "input")};
}

/// `contains` of a set whose containment of sets is contains_certified: a set or points.
template <class Set>
py::object contains_of(const Set &C, const py::object &S, const std::string &method, Tol tol) {
    if (py::isinstance<sets::ContSet>(S)) {
        const sets::ContSet &inner = py::cast<const sets::ContSet &>(S);
        return py::bool_(C.contains_certified(inner, method, tol).first);
    }
    return values(C.contains(point_of(S, "the points"), method, tol));
}

/// The problem of falsify, from keywords.
inline dynamics::FalsifyProblem falsify_problem(const py::object &initial_set, double t_final,
                                                const py::object &input_set, double t_start,
                                                const py::object &input) {
    dynamics::FalsifyProblem problem;
    problem.initial_set = set_of(initial_set);
    if (!input_set.is_none()) {
        problem.input_set = set_of(input_set);
    }
    problem.t_start = t_start;
    problem.t_final = t_final;
    if (!input.is_none()) {
        problem.input = point_of(input, "the nominal input");
    }
    return problem;
}

/// `falsify` of the system for Python.
template <class Sys>
dynamics::FalsifyResult
falsify_of(const Sys &sys, const std::vector<specification::Specification> &specs,
           const py::object &initial_set, double t_final, const py::object &input_set,
           double t_start, const py::object &input, const std::string &algorithm, double max_time,
           std::optional<int64_t> n_const_inp, std::optional<double> time_step, double big_m) {
    return dynamics::falsify(sys, falsify_problem(initial_set, t_final, input_set, t_start, input),
                             specs, {algorithm, max_time, n_const_inp, time_step, big_m});
}

/// The problem of reach, from keywords; the initial set of the class S (default: a zonotope).
template <class S = sets::Zonotope>
dynamics::ReachProblem<S> reach_problem(const std::optional<std::type_identity_t<S>> &initial_set,
                                        const std::optional<sets::Zonotope> &input_set,
                                        const std::optional<sets::Zonotope> &disturbance_set,
                                        const std::optional<sets::Zonotope> &noise_set,
                                        const py::object &input, double t_final) {
    return dynamics::ReachProblem<S>{initial_set,     input_set, t_final,
                                     disturbance_set, noise_set, optional_array(input, "input")};
}

/// The steps of an algorithm written in Python as a generator: each object it yields has the set
/// time_point and, optionally, time_interval and length (cora.dynamics.Step); it ends with the
/// generator.
class GeneratorSteps {
  public:
    /// The steps of `generator` from the initial set `initial`.
    GeneratorSteps(py::object generator, sets::Zonotope initial)
        : generator_(std::move(generator)), initial_(std::move(initial)) {}

    /// The set before the first step.
    sets::Zonotope initial() const { return initial_; }

    /// The next step the generator yields, none after its last.
    std::optional<dynamics::alg::Step<>> next() {
        // None after the last step
        const py::object step =
            py::module_::import("builtins").attr("next")(generator_, py::none());
        if (step.is_none()) {
            return std::nullopt;
        }
        dynamics::alg::Step<> out{py::cast<sets::Zonotope>(step.attr("time_point"))};
        if (py::hasattr(step, "time_interval") && !step.attr("time_interval").is_none()) {
            out.time_interval = py::cast<sets::Zonotope>(step.attr("time_interval"));
        }
        if (py::hasattr(step, "length") && !step.attr("length").is_none()) {
            out.length = py::cast<double>(step.attr("length"));
        }
        return out;
    }

  private:
    py::object generator_;
    sets::Zonotope initial_;
};

// The binders: each one registers one class or module of the package.
} // namespace cora::python

void bind_rng(py::module_ &m);
void bind_errors(py::module_ &m);
void bind_table(py::module_ &m);
void bind_progress(py::module_ &m);
void bind_linprog(py::module_ &m);
void bind_milinprog(py::module_ &m);
void bind_settings(py::module_ &m);
void bind_backend(py::module_ &m);
void bind_tensor_ops(py::module_ &m);
void bind_cont_set(py::module_ &m);
void bind_interval(py::module_ &m);
void bind_empty_set(py::module_ &m);
void bind_fullspace(py::module_ &m);
void bind_zonotope(py::module_ &m);
void bind_con_zonotope(py::module_ &m);
void bind_zono_bundle(py::module_ &m);
void bind_polytope(py::module_ &m);
void bind_polygon(py::module_ &m);
void bind_ellipsoid(py::module_ &m);
void bind_capsule(py::module_ &m);
void bind_poly_zonotope(py::module_ &m);
// ... and the next ones, in the order of the module.
void bind_con_poly_zono(py::module_ &m);
void bind_spectra_shadow(py::module_ &m);
void bind_mat_exp(py::module_ &m);
void bind_mat_zonotope(py::module_ &m);
void bind_operators(py::module_ &m);
void bind_problems(py::module_ &m);
void bind_dynamics(py::module_ &m);
void bind_linear_sys(py::module_ &m);
void bind_krylov_subspace(py::module_ &m);
void bind_nonlinear_sys(py::module_ &m);
void bind_nonlinear_sys_dt(py::module_ &m);
void bind_conformance(py::module_ &m);
void bind_identification(py::module_ &m);
void bind_level_set(py::module_ &m);
void bind_taylm(py::module_ &m);
void bind_zoo(py::module_ &m);
void bind_prob_zonotope(py::module_ &m);
void bind_nonlin_das_sys(py::module_ &m);
void bind_lin_param_sys(py::module_ &m);
void bind_lin_prob_sys(py::module_ &m);
void bind_nonlin_param_sys(py::module_ &m);
void bind_vnnlib(py::module_ &m);
void bind_neural_network(py::module_ &m);
// ... and the next ones, in the order of the module.
void bind_train(py::module_ &m);
#ifdef CORACPP_PYTHON_TORCH // NOLINT(backend): reinforcement learning needs torch tensors
void bind_rl(py::module_ &m);
#endif
void bind_verify(py::module_ &m);
void bind_verify_strategies(py::module_ &m);
void bind_methods(py::module_ &m);
void bind_plot(py::module_ &m);
void bind_specification(py::module_ &m);
void bind_stl_interval(py::module_ &m);
void bind_stl(py::module_ &m);
void bind_signals(py::module_ &m);
void bind_atomic_proposition(py::module_ &m);
void bind_analyzers(py::module_ &m);
void bind_hybrid(py::module_ &m);
void bind_partition(py::module_ &m);
void bind_road(py::module_ &m);
void bind_markov_chain(py::module_ &m);
void bind_traffic(py::module_ &m);
void bind_spaceex(py::module_ &m);
void bind_lean(py::module_ &m);
void bind_help(py::module_ &m);
void bind_mcp(py::module_ &m);
void bind_algorithms(py::module_ &m);
void bind_display(py::module_ &m);

/// A function of Python that the library keeps: freed with the GIL held, or left alone once the
/// interpreter is gone.
inline std::shared_ptr<py::object> kept_function(const py::object &f) {
    return {new py::object(f), [](py::object *o) {
                if (!cora::python::python_alive()) {
                    o->release();
                    delete o;
                    return;
                }
                py::gil_scoped_acquire gil;
                delete o;
            }};
}

/// Refuses bool(result): a result object is no verdict, and an object without a truth value counts
/// as true, also one that says "violated". `ask` names the members to read instead.
template <class T, class... Options>
void def_no_truth_value(py::class_<T, Options...> &cls, const std::string &ask) {
    cls.def(
        "__bool__",
        [ask](const T &) -> bool {
            CORA_FAIL(cora::Error::wrong_value, "a result has no truth value: " + ask);
        },
        "Not a truth value: read the members.");
}

/// The display of a class with record(): str (its block, or its JSON object), repr (its header),
/// _repr_html_ (Jupyter), to_json and print_code.
template <class T, class... Options>
void def_display(py::class_<T, Options...> &cls) {
    cls.def("__str__", [](const T &obj) { return cora::display(obj); })
        .def("__repr__", [](const T &obj) { return "<" + cora::header(obj.record()) + ">"; })
        .def("_repr_html_", [](const T &obj) { return cora::display_html(obj.record()); })
        .def(
            "to_json", [](const T &obj) { return cora::to_json(obj.record()); },
            cora::docs::to_json_Record)
        .def(
            "print_code",
            [](const T &obj, const std::string &format) {
                return cora::print(obj.record(), cora::code_format(format));
            },
            py::arg("format") = "python", cora::docs::print_Record_Format);
}

/// isequal(other, tol), == and != of a class with a method isequal; == of another type is
/// NotImplemented.
template <class T, class... Options>
py::class_<T, Options...> &def_equality(py::class_<T, Options...> &cls, const char *doc) {
    cls.def(
           "isequal", [](const T &a, const T &b, cora::Tol tol) { return a.isequal(b, tol); },
           py::arg("other"), py::arg("tol") = py::none(), doc)
        .def("__eq__",
             [](const T &a, const py::object &b) -> py::object {
                 return py::isinstance<T>(b) ? py::cast(a.isequal(b.cast<const T &>()))
                                             : cora::python::not_implemented();
             })
        .def("__ne__", [](const T &a, const py::object &b) -> py::object {
            return py::isinstance<T>(b) ? py::cast(!a.isequal(b.cast<const T &>()))
                                        : cora::python::not_implemented();
        });
    return cls;
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
