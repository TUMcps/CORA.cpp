// bind_level_set - the Python binding of level set
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::tensor;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The comparison of a constraint from its CORA string.
CompOp comp_op_of(const std::string &op) {
    if (op == "<=") {
        return CompOp::le;
    }
    if (op == "<") {
        return CompOp::lt;
    }
    if (op == "==") {
        return CompOp::eq;
    }
    CORA_FAIL(Error::wrong_value, "a comparison is '<=', '<' or '==', got '" + op + "'");
}

/// The CORA string of a comparison.
const char *comp_op_name(CompOp op) {
    return op == CompOp::le ? "<=" : op == CompOp::lt ? "<" : "==";
}

/// A LevelSet from Python arguments.
auto aux_from_expressions(const std::vector<Expr> &eq, int64_t n,
                          const std::vector<std::string> &ops) {
    std::vector<CompOp> o;
    o.reserve(ops.size());
    for (const std::string &s : ops) {
        o.push_back(comp_op_of(s));
    }
    return LevelSet(eq, n, std::move(o));
}

/// LevelSet `enclose_points` for Python.
auto aux_enclose_points(const py::object &points, const std::string &method, int order) {
    return LevelSet::enclose_points(tensor_of(points, "the points"), method, order);
}

/// LevelSet `generate_random` for Python.
auto aux_generate_random(cora::Rng &rng, std::optional<int64_t> n,
                         std::optional<int64_t> nr_equations, const std::vector<std::string> &ops,
                         int max_exponent) {
    std::vector<CompOp> o;
    o.reserve(ops.size());
    for (const std::string &s : ops) {
        o.push_back(comp_op_of(s));
    }
    return LevelSet::generate_random(rng, n, nr_equations, o, max_exponent);
}

/// A LevelSet from Python arguments.
auto aux_from_expression(const Expr &eq, int64_t n, const std::string &op) {
    return LevelSet(eq, n, comp_op_of(op));
}

/// LevelSet `comp_ops` for Python.
auto aux_comp_ops(const LevelSet &L) {
    std::vector<std::string> out;
    for (const CompOp op : L.comp_ops()) {
        out.emplace_back(comp_op_name(op));
    }
    return out;
}

/// LevelSet `contains` for Python.
py::object aux_contains(const LevelSet &L, const py::object &S, const std::string &method,
                        Tol tol) {
    if (py::isinstance<Interval>(S)) {
        return py::bool_(L.contains(py::cast<Interval>(S), method, tol));
    }
    return values(L.contains(point_of(S, "the points"), method, tol));
}

/// LevelSet `fun_han` for Python.
py::object aux_fun_han(const LevelSet &L, const py::object &x) {
    if (py::isinstance<Interval>(x)) {
        return py::cast(L.fun_han(py::cast<Interval>(x)));
    }
    return matrix(L.fun_han(point_of(x, "the points")));
}

/// LevelSet `is_intersecting` for Python.
auto aux_is_intersecting(const LevelSet &L, const py::object &S, const std::string &method,
                         Tol tol) {
    return L.is_intersecting(set_of(S).get(), method, tol);
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_level_set(py::module_ &m) {
    py::class_<LevelSet, ContSet> cls(m, "LevelSet", docs::LevelSet);
    m.attr("LevelSet").attr("__array_ufunc__") = py::none();


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init<const Ellipsoid &>(), py::arg("E"), docs::LevelSet_LevelSet_Ellipsoid)
        .def(py::init(&aux_from_expressions), py::arg("eq"), py::arg("n"), py::arg("ops"),
             docs::LevelSet_LevelSet_vectorExpr_int64t_vectorCompOp)
        .def(py::init(&aux_from_expression), py::arg("eq"), py::arg("n"), py::arg("op"),
             docs::LevelSet_LevelSet_vectorExpr_int64t_vectorCompOp)
        .def_static("empty", &LevelSet::empty, py::arg("n"), docs::LevelSet_empty)
        .def_static("inf", &LevelSet::inf, py::arg("n"), docs::LevelSet_inf);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly("comp_ops", &aux_comp_ops, docs::LevelSet_comp_ops)
        .def_property_readonly("num_equations", &LevelSet::num_equations,
                               docs::LevelSet_num_equations);


    // Operations ----------------------------------------------------------------------------------

    cls.def("complement", &LevelSet::complement, docs::LevelSet_complement)
        .def_static("enclose_points", &aux_enclose_points, py::arg("points"),
                    py::arg("method") = "multiple", py::arg("order") = 4,
                    docs::LevelSet_enclose_points)
        .def_static("generate_random", &aux_generate_random, py::arg("rng"),
                    py::arg("n") = py::none(), py::arg("nr_equations") = py::none(),
                    py::arg("ops") = std::vector<std::string>{"<=", "<"},
                    py::arg("max_exponent") = 3, docs::LevelSet_generate_random)
        .def("isequal", &LevelSet::isequal, py::arg("other"), py::arg("tol") = py::none(),
             docs::LevelSet_isequal)
        .def("contains", &aux_contains, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::LevelSet_contains_Tensor_string_Tol)
        .def("fun_han", &aux_fun_han, py::arg("x"), docs::LevelSet_fun_han_Tensor)
        .def("gradient", &LevelSet::gradient, py::arg("i"), py::arg("j"), docs::LevelSet_gradient)
        .def("intersect", &LevelSet::intersect, py::arg("S"), docs::LevelSet_intersect)
        .def("is_intersecting", &aux_is_intersecting, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::LevelSet_is_intersecting_ContSet_string_Tol)
        .def("split_equality", &LevelSet::split_equality, docs::LevelSet_split_equality)
        .def("tighten_domain", &LevelSet::tighten_domain, py::arg("I"),
             py::arg("type") = "forwardBackward", docs::LevelSet_tighten_domain);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
