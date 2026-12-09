// bind_level_set - the Python binding of level set
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tolerance.h"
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
    CORA_FAIL(Error::wrong_value, "LevelSet: a comparison is '<=', '<' or '==', got '" + op + "'");
}

/// The CORA string of a comparison.
const char *comp_op_name(CompOp op) {
    return op == CompOp::le ? "<=" : op == CompOp::lt ? "<" : "==";
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_level_set(py::module_ &m) {
    // a level set is built from expressions and strings, and queried with arrays or intervals
    py::class_<LevelSet, ContSet>(m, "LevelSet", docs::LevelSet)
        .def(py::init(
                 [](const std::vector<Expr> &eq, int64_t n, const std::vector<std::string> &ops) {
                     std::vector<CompOp> o;
                     o.reserve(ops.size());
                     for (const std::string &s : ops) {
                         o.push_back(comp_op_of(s));
                     }
                     return LevelSet(eq, n, std::move(o));
                 }),
             py::arg("eq"), py::arg("n"), py::arg("ops"), docs::LevelSet_LevelSet)
        .def(py::init([](const Expr &eq, int64_t n, const std::string &op) {
                 return LevelSet(eq, n, comp_op_of(op));
             }),
             py::arg("eq"), py::arg("n"), py::arg("op"), docs::LevelSet_LevelSet)
        // the two constants, the constraints and the queries
        .def_static("empty", &LevelSet::empty, py::arg("n"), docs::LevelSet_empty)
        .def_static("inf", &LevelSet::inf, py::arg("n"), docs::LevelSet_inf)
        .def_property_readonly("num_equations", &LevelSet::num_equations,
                               docs::LevelSet_num_equations)
        .def_property_readonly(
            "comp_ops",
            [](const LevelSet &L) {
                std::vector<std::string> out;
                for (const CompOp op : L.comp_ops()) {
                    out.emplace_back(comp_op_name(op));
                }
                return out;
            },
            docs::LevelSet_comp_ops)
        // the values and the derivatives of the constraints
        .def("gradient", &LevelSet::gradient, py::arg("i"), py::arg("j"), docs::LevelSet_gradient)
        // fun_han takes points or an interval
        .def(
            "fun_han",
            [](const LevelSet &L, const py::object &x) -> py::object {
                if (py::isinstance<Interval>(x)) {
                    return py::cast(L.fun_han(py::cast<Interval>(x)));
                }
                return matrix(L.fun_han(point_of(x, "the points")));
            },
            py::arg("x"), docs::LevelSet_fun_han)
        // contains takes points or an interval
        .def(
            "contains",
            [](const LevelSet &L, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Interval>(S)) {
                    return py::bool_(L.contains(py::cast<Interval>(S), method, tol));
                }
                return values(L.contains(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::LevelSet_contains_2)
        // is_intersecting goes through the interval enclosure of the other set
        .def(
            "is_intersecting",
            [](const LevelSet &L, const py::object &S, const std::string &method, Tol tol) {
                return L.is_intersecting(set_of(S).get(), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::LevelSet_is_intersecting_2)
        // the contractor, the complement and the split
        .def("tighten_domain", &LevelSet::tighten_domain, py::arg("I"),
             py::arg("type") = "forwardBackward", docs::LevelSet_tighten_domain)
        // the intersection with a polynomial zonotope
        .def("intersect", &LevelSet::intersect, py::arg("S"), docs::LevelSet_intersect)
        // the complement of an inequality
        .def("complement", &LevelSet::complement, docs::LevelSet_complement)
        // the equality part and the rest
        .def("split_equality", &LevelSet::split_equality, docs::LevelSet_split_equality);
    // numpy raises on an operator instead of making an object array
    m.attr("LevelSet").attr("__array_ufunc__") = py::none();
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
