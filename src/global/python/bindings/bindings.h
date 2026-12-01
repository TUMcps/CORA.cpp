// bindings - what the binding files of the Python package share: includes, helpers, binders
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/level_set/level_set.h"
#include "cora/cont_set/registry.h"
#include "cora/cont_set/taylm/taylm.h"
#include "cora/global/oracle/empty_set.h"
#include "cora/global/oracle/interval_matrix.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/plot/plot.h"
#include "cora/global/rng.h"
#include "cora/global/threads.h"
#include "cora/hybrid_dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/train.h"
#include "global/python/convert.h"
#ifdef CORACPP_TORCH // NOLINT(backend): the losses and custom passes exist only with libtorch
#include "cora/nn/train/custom_backward.h"
#include "cora/nn/train/loss.h"
#endif
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include <limits>
#include <map>
#include <set>
#include <variant>
using namespace cora;
using namespace cora::python;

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
    for (std::size_t i = 0; i < points.size(); ++i)
        for (py::ssize_t k = 0; k < 3; ++k) view(i, k) = points[i][static_cast<std::size_t>(k)];
    return out;
}

/// Whether o is a plain number.
inline bool is_number(const py::handle &o) {
    return py::isinstance<py::float_>(o) || py::isinstance<py::int_>(o);
}

/// The empty members of a set of the batch shape `batch` as a numpy bool array of that shape.
inline py::array_t<bool> empty_mask_array(const EmptyMask &mask, const Shape &batch) {
    const std::vector<uint8_t> f = mask.flags(batch);
    py::array_t<bool> a(std::vector<py::ssize_t>(batch.begin(), batch.end()));
    std::copy(f.begin(), f.end(), a.mutable_data());
    return a;
}

/// An optional point argument (n): None stays empty, a number is a point of one coordinate (one
/// value for all).
inline std::optional<Tensor> optional_point(const py::object &o, const char *what) {
    if (o.is_none()) return std::nullopt;
    return point_of(o, what);
}

inline py::object not_implemented() {
    return py::reinterpret_borrow<py::object>(Py_NotImplemented);
}

/// A set, or points as the interval [p, p], as the operand of a whole space (defined below).
inline Set operand_set(const py::object &o);

/// The matrices of a Python list of arrays, for quad_map.
inline std::vector<Tensor> matrix_list_of(const py::list &Q) {
    std::vector<Tensor> out;
    for (const py::handle &M : Q) out.push_back(tensor_of(M, "a matrix of Q"));
    return out;
}

/// A Python number or array as the operand of a box: a number is one entry, else as it is.
inline Tensor operand(const Interval &I, const py::object &o, const char *what) {
    if (is_number(o)) return I.inf().full_like({1}, py::cast<double>(o));
    return point_of(o, what);
}

/// A set, or points as the interval [p, p], as the operand of a whole space.
inline Set operand_set(const py::object &o) {
    if (py::isinstance<ContSet>(o)) return set_of(o);
    const Tensor p = point_of(o, "the point");
    return Set(Interval(p, p));
}

/// The matrices of a cubic map T[i][k] from Python: a list of rows, each a list of arrays.
inline std::vector<std::vector<Tensor>> matrices_of(const py::list &T) {
    std::vector<std::vector<Tensor>> out;
    for (const py::handle &row : T) {
        out.emplace_back();
        for (const py::handle &M : py::reinterpret_borrow<py::sequence>(row))
            out.back().push_back(tensor_of(M, "a matrix of T"));
    }
    return out;
}

using Indices = std::vector<std::vector<int64_t>>;

/// The exponent matrix E (p, h) of Python, as one column of p exponents per generator.
inline Exponents exponents_from_python(const py::object &E, std::size_t generators) {
    if (E.is_none()) {
        // CORA's default: the identity, a factor per generator
        Exponents out(generators, std::vector<int>(generators, 0));
        for (std::size_t j = 0; j < generators; ++j) out[j][j] = 1;
        return out;
    }
    const py::object rows = py::hasattr(E, "tolist") ? E.attr("tolist")() : py::object(E);
    const auto matrix = py::cast<std::vector<std::vector<int64_t>>>(rows);
    Exponents out(generators);
    for (std::size_t j = 0; j < generators; ++j)
        for (const auto &row : matrix) {
            if (row.size() != generators)
                CORA_FAIL(Error::wrong_input_in_constructor,
                          "PolyZonotope: E needs one column per generator of G");
            out[j].push_back(int(row[j]));
        }
    return out;
}

/// The tensor of an optional generator matrix: none is a matrix without columns.
inline Tensor generators_from_python(const py::object &G, const Tensor &c, const char *what) {
    // a missing matrix has no row and the dimension of the center (n)
    return G.is_none() ? c.zeros_like({0, c.shape().back()}) : tensor_of(G, what);
}

/// The time points of a simulation as one array, the time first: (steps + 1, ..., n, N).
inline py::object stack_time(const std::vector<Tensor> &points) {
    if (points.empty()) CORA_FAIL(Error::report_to_dev, "cora: a simulation without time points");
#ifdef CORACPP_PYTHON_TORCH
    if (is_torch(points[0])) {
        std::vector<torch::Tensor> all;
        all.reserve(points.size());
        for (const Tensor &x : points) all.push_back(to_torch(x));
        return py::cast(torch::stack(torch::broadcast_tensors(all), 0));
    }
#endif
    py::list all;
    for (const Tensor &x : points) all.append(matrix(x));
    return py::module_::import("numpy").attr("stack")(all);
}

/// The points of the trajectories of simulate (K, N, n) as one array (the shape of `start` is that
/// of the start points, whose leading dimensions simulate flattened).
inline py::object stack_time(const Trajectory &T, const Tensor &start) {
    std::vector<Tensor> points;
    points.reserve(std::size_t(T.num_steps()));
    for (int64_t k = 0; k < T.num_steps(); ++k)
        points.push_back(T.points_at(k).reshape(Shape(start.shape())));
    return stack_time(points);
}

/// The same for the points of simulate_random, rows (N, n).
inline py::object stack_time(const Trajectory &T) {
    std::vector<Tensor> points;
    points.reserve(std::size_t(T.num_steps()));
    for (int64_t k = 0; k < T.num_steps(); ++k) points.push_back(T.points_at(k));
    return stack_time(points);
}

/// The algorithm name kwargs give (popped from it), else `fallback`.
inline std::string pop_alg(py::dict &kwargs, const std::string &fallback) {
    if (!kwargs.contains("alg")) return fallback;
    const std::string name = py::cast<std::string>(kwargs["alg"]);
    PyDict_DelItemString(kwargs.ptr(), "alg");
    return name;
}

/// The algorithms registered from Python, {(system, operation, name): function}.
inline py::dict registered_algorithms() {
    return py::module_::import("cora.extend").attr("ALGORITHMS");
}

/// The names of the algorithms registered from Python for (system, operation).
inline std::vector<std::string> registered_names(const char *system, const char *operation) {
    std::vector<std::string> names;
    for (const auto &item : registered_algorithms()) {
        const py::tuple key = py::reinterpret_borrow<py::tuple>(item.first);
        if (py::cast<std::string>(key[0]) == system && py::cast<std::string>(key[1]) == operation)
            names.push_back(py::cast<std::string>(key[2]));
    }
    return names;
}

/// The keyword `key` of an operation, which must be given.
inline py::object required(const py::kwargs &kwargs, const char *key, const char *operation) {
    if (!kwargs.contains(key))
        CORA_FAIL(Error::wrong_value,
                  std::string(operation) + ": the keyword '" + key + "' is missing");
    return kwargs[key];
}

/// An operation run from keyword arguments: the problem P and an algorithm of the variant V,
/// built in or registered from Python; `extra` names keywords the caller takes itself. One
/// positional argument is the first field of P (the initial set or state).
template <class P, class V, class Run>
inline py::object run_with_kwargs(const py::object &self, const char *operation,
                                  const py::args &args, const py::kwargs &kwargs,
                                  const std::vector<std::string> &extra, Run run,
                                  const std::function<void(const P &)> &validate = {}) {
    const std::string system_name = py::str(py::type::of(self).attr("__name__"));
    const char *system = system_name.c_str();
    py::dict rest; // a copy: the keys used are removed
    for (const auto &item : kwargs) rest[item.first] = item.second;
    const char *first = std::get<0>(P::fields()).name;
    if (args.size() > 1 || (args.size() == 1 && kwargs.contains(first)))
        CORA_FAIL(Error::wrong_value, std::string(operation) + ": give " + first +
                                          " as the one positional argument, the rest by keyword");
    if (args.size() == 1) rest[first] = args[0];
    for (const std::string &k : extra)
        if (rest.contains(k.c_str())) PyDict_DelItemString(rest.ptr(), k.c_str());
    const std::vector<std::string> builtin = algorithm_names<V>();
    const std::string name = pop_alg(rest, builtin.front());
    const P problem = fill(P{}, rest);
    const std::string where = operation;
    if (std::optional<V> alg = algorithm<V>(name, rest)) {
        // the problem, this algorithm's options and the caller's keywords are known
        std::vector<std::string> known = field_names<P>();
        std::visit(
            [&](const auto &a) {
                for (const std::string &f : field_names<std::decay_t<decltype(a)>>())
                    known.push_back(f);
            },
            *alg);
        for (const std::string &k : extra) known.push_back(k);
        known.emplace_back("alg");
        const std::vector<std::string> others =
            algorithm_fields<V>(std::make_index_sequence<std::variant_size_v<V>>());
        refuse_leftovers(rest, known, where, others, name);
        return run(problem, *alg);
    }
    // an algorithm of Python: the same problem checks, then the function with the other keywords
    const py::dict algorithms = registered_algorithms();
    const py::tuple key = py::make_tuple(system, operation, name);
    if (!algorithms.contains(key) || !validate) {
        std::vector<std::string> names = builtin;
        for (const std::string &r : registered_names(system, operation)) names.push_back(r);
        CORA_FAIL(Error::wrong_value, unknown_algorithm(name, names, where));
    }
    validate(problem);
    return algorithms[key](self, py::cast(problem), **rest);
}

/// The algorithm of the variant named `name`, filled from kwargs; refuses what is left over.
template <class Variant>
inline Variant step_algorithm(const std::string &name, py::dict kwargs, const std::string &where) {
    const std::optional<Variant> a = algorithm<Variant>(name, kwargs);
    if (!a)
        CORA_FAIL(Error::wrong_value, unknown_algorithm(name, algorithm_names<Variant>(), where));
    std::vector<std::string> known;
    std::visit([&](const auto &alg) { known = field_names<std::decay_t<decltype(alg)>>(); }, *a);
    const std::vector<std::string> others =
        algorithm_fields<Variant>(std::make_index_sequence<std::variant_size_v<Variant>>());
    refuse_leftovers(kwargs, known, where, others, name);
    return *a;
}

/// An optional array from Python: None, or a point as point_of reads it.
inline std::optional<Tensor> optional_array(const py::object &o, const char *what) {
    if (o.is_none()) return std::nullopt;
    return point_of(o, what);
}

/// An optional array to Python: None, or the array of its backend.
inline py::object optional_values(const std::optional<Tensor> &t) {
    return t ? values(*t) : py::object(py::none());
}

/// The problem of reach, from keywords.
inline ReachProblem<> reach_problem(const std::optional<Zonotope> &initial_set,
                                    const std::optional<Zonotope> &input_set,
                                    const std::optional<Zonotope> &disturbance_set,
                                    const std::optional<Zonotope> &noise_set,
                                    const py::object &input, double t_final) {
    return ReachProblem<>{initial_set,     input_set, t_final,
                          disturbance_set, noise_set, optional_array(input, "input")};
}

/// The time points of a simulation (steps, N, n) from torch or numpy as one Tensor (N, n) each.
inline std::vector<Tensor> trajectories(const py::object &o) {
    std::vector<Tensor> x;
#ifdef CORACPP_PYTHON_TORCH
    py::detail::make_caster<torch::Tensor> torch_caster;
    if (torch_caster.load(o, /*convert=*/false)) {
        for (const torch::Tensor &t : py::cast<torch::Tensor>(o).unbind(0))
            x.push_back(from_torch(t));
        return x;
    }
#endif
    for (const py::handle &step : o) x.push_back(host_tensor(step, false));
    return x;
}

// The binders: each one registers one class or module of the package.
void bind_rng(py::module_ &m);
void bind_errors(py::module_ &m);
void bind_settings(py::module_ &m);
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
void bind_mat_exp(py::module_ &m);
void bind_mat_zonotope(py::module_ &m);
void bind_operators(py::module_ &m);
void bind_problems(py::module_ &m);
void bind_linear_sys(py::module_ &m);
void bind_nonlinear_sys(py::module_ &m);
void bind_nonlinear_sys_dt(py::module_ &m);
void bind_conformance(py::module_ &m);
void bind_identification(py::module_ &m);
void bind_level_set(py::module_ &m);
void bind_taylm(py::module_ &m);
void bind_nonlin_das_sys(py::module_ &m);
void bind_lin_param_sys(py::module_ &m);
void bind_neural_network(py::module_ &m);
// ... and the next ones, in the order of the module.
void bind_train(py::module_ &m);
#ifdef CORACPP_PYTHON_TORCH // NOLINT(backend): reinforcement learning needs torch tensors
void bind_rl(py::module_ &m);
#endif
void bind_verify(py::module_ &m);
void bind_plot(py::module_ &m);
void bind_specification(py::module_ &m);
void bind_stl_interval(py::module_ &m);
void bind_stl(py::module_ &m);
void bind_hybrid(py::module_ &m);
void bind_lean(py::module_ &m);

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
