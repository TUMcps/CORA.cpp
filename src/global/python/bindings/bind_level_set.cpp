// bind_level_set - the Python binding of level set
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/python/bindings/bindings.h"

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The comparison of a constraint from its CORA string.
CompOp comp_op_of(const std::string &op) {
    if (op == "<=") return CompOp::le;
    if (op == "<") return CompOp::lt;
    if (op == "==") return CompOp::eq;
    CORA_FAIL(Error::wrong_value, "LevelSet: a comparison is '<=', '<' or '==', got '" + op + "'");
}

/// The CORA string of a comparison.
const char *comp_op_name(CompOp op) {
    return op == CompOp::le ? "<=" : op == CompOp::lt ? "<" : "==";
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_level_set(py::module_ &m) {
    // a level set is built from expressions and strings, and queried with arrays or boxes
    py::class_<LevelSet, ContSet>(m, "LevelSet",
                                  "The level set {x | f_i(x) ~ 0}: every constraint f_i (an Expr "
                                  "of the states) holds with its comparison '<=', '<' or '=='.")
        .def(py::init(
                 [](const std::vector<Expr> &eq, int64_t n, const std::vector<std::string> &ops) {
                     std::vector<CompOp> o;
                     o.reserve(ops.size());
                     for (const std::string &s : ops) o.push_back(comp_op_of(s));
                     return LevelSet(eq, n, std::move(o));
                 }),
             py::arg("eq"), py::arg("n"), py::arg("ops"),
             "Constraints eq[i] ops[i] 0 on n states; ops are '<=', '<' or '=='")
        .def(py::init([](const Expr &eq, int64_t n, const std::string &op) {
                 return LevelSet(eq, n, comp_op_of(op));
             }),
             py::arg("eq"), py::arg("n"), py::arg("op"), "One constraint eq op 0 on n states")
        // the two constants, the constraints and the queries
        .def_static("empty", &LevelSet::empty, py::arg("n"), "The empty set of n dimensions")
        .def_static("inf", &LevelSet::inf, py::arg("n"), "The whole space of n dimensions")
        .def_property_readonly("num_equations", &LevelSet::num_equations,
                               "The number of constraints")
        .def_property_readonly(
            "comp_ops",
            [](const LevelSet &L) {
                std::vector<std::string> out;
                for (const CompOp op : L.comp_ops()) out.emplace_back(comp_op_name(op));
                return out;
            },
            "The comparisons of the constraints")
        // the values and the derivatives of the constraints
        .def("gradient", &LevelSet::gradient, py::arg("i"), py::arg("j"),
             "The derivative of constraint i with respect to state j")
        // fun_han takes points or a box
        .def(
            "fun_han",
            [](const LevelSet &L, const py::object &x) -> py::object {
                if (py::isinstance<Interval>(x)) return py::cast(L.fun_han(py::cast<Interval>(x)));
                return matrix(L.fun_han(point_of(x, "the points")));
            },
            py::arg("x"), "The constraints at the points x (n, N), or over the box x")
        // contains takes points or a box
        .def(
            "contains",
            [](const LevelSet &L, const py::object &S, const std::string &method, Tol tol) {
                if (py::isinstance<Interval>(S))
                    return L.contains(py::cast<Interval>(S), method, tol);
                return L.contains(point_of(S, "the points"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether all points (N, n), or the box S, satisfy every constraint")
        // is_intersecting goes through the box of the other set
        .def(
            "is_intersecting",
            [](const LevelSet &L, const py::object &S, const std::string &method, Tol tol) {
                return L.is_intersecting(set_of(S).get(), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "False if the box of S shows that S and the level set are disjoint")
        // the contractor, the complement and the split
        .def("tighten_domain", &LevelSet::tighten_domain, py::arg("I"),
             py::arg("type") = "forwardBackward",
             "The box I cut to the solutions of f = 0, or None if there are none")
        // the intersection with a polynomial zonotope
        .def("intersect", &LevelSet::intersect, py::arg("S"),
             "A polynomial zonotope that holds the intersection with S (one '==' constraint), or "
             "None if the contraction of the box of S shows it empty")
        // the complement of an inequality
        .def("complement", &LevelSet::complement,
             "The complement of a single '<' or '<=' constraint")
        // the equality part and the rest
        .def("split_equality", &LevelSet::split_equality,
             "The equality part and the inequality part, None for a part without constraints");
    // numpy raises on an operator instead of making an object array
    m.attr("LevelSet").attr("__array_ufunc__") = py::none();
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
