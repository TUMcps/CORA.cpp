// bind_stl - the Python binding of stl
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/python/bindings/bindings.h"

#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::specification;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// An STL expression from a Python operand: an StlExpr, or a number as a constant.
StlExpr stl_expr(const py::object &o) {
    if (py::isinstance<StlExpr>(o)) {
        return o.cast<StlExpr>();
    }
    return StlExpr(o.cast<double>());
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The expressions and formulas of signal temporal logic.
void bind_stl(py::module_ &m) {
    py::class_<StlExpr>(m, "StlExpr", docs::StlExpr)
        .def(py::init<double>(), py::arg("c"), docs::StlExpr_StlExpr)
        .def_static("variable", &StlExpr::variable, py::arg("name"), py::arg("index"),
                    docs::StlExpr_variable)
        .def_static("variables", &StlExpr::variables, py::arg("name"), py::arg("n"),
                    docs::StlExpr_variables)
        .def_property_readonly("name", &StlExpr::name, docs::StlExpr_name)
        .def_property_readonly("index", &StlExpr::index, docs::StlExpr_index)
        .def_property_readonly("value", &StlExpr::value, docs::StlExpr_value)
        // the queries, the arithmetic operators and the comparisons
        .def("variable_names", &StlExpr::variable_names, docs::StlExpr_variable_names)
        .def("is_linear", &StlExpr::is_linear, docs::StlExpr_is_linear)
        .def("power", &StlExpr::power, py::arg("k"), docs::StlExpr_power)
        .def("isequal", &StlExpr::isequal, py::arg("other"), docs::StlExpr_isequal)
        .def("__add__", [](const StlExpr &a, const py::object &b) { return a.plus(stl_expr(b)); })
        .def("__radd__", [](const StlExpr &a, const py::object &c) { return stl_expr(c).plus(a); })
        .def("__sub__", [](const StlExpr &a, const py::object &b) { return a.minus(stl_expr(b)); })
        .def("__rsub__", [](const StlExpr &a, const py::object &c) { return stl_expr(c).minus(a); })
        .def("__mul__", [](const StlExpr &a, const py::object &b) { return a.times(stl_expr(b)); })
        .def("__rmul__", [](const StlExpr &a, const py::object &c) { return stl_expr(c).times(a); })
        .def("__pow__", [](const StlExpr &a, double k) { return a.power(k); })
        // a comparison of expressions is a formula
        .def("__lt__", [](const StlExpr &a, const py::object &b) { return a.lt(stl_expr(b)); })
        .def("__le__", [](const StlExpr &a, const py::object &b) { return a.le(stl_expr(b)); })
        .def("__gt__", [](const StlExpr &a, const py::object &b) { return a.gt(stl_expr(b)); })
        .def("__ge__", [](const StlExpr &a, const py::object &b) { return a.ge(stl_expr(b)); })
        .def("__str__", &StlExpr::to_string)
        .def("__repr__", [](const StlExpr &e) { return "StlExpr(" + e.to_string() + ")"; });
    // the formulas: construction, the logic, the temporal operators and the rewriting
    py::class_<Stl>(m, "Stl", docs::Stl)
        .def(py::init<bool>(), py::arg("value"), docs::Stl_Stl)
        // the properties of a node
        .def_property_readonly("temporal", &Stl::temporal, docs::Stl_temporal)
        .def_property_readonly("id", &Stl::id, docs::Stl_id)
        .def_property_readonly("lower", &Stl::from,
                               "The start of the window of a temporal operator")
        .def_property_readonly("upper", &Stl::to, "The end of the window of a temporal operator")
        // the logic and the temporal operators
        .def("not_", &Stl::not_, docs::Stl_not_)
        .def("and_", &Stl::and_, py::arg("other"), docs::Stl_and_)
        .def("or_", &Stl::or_, py::arg("other"), docs::Stl_or_)
        .def("implies", &Stl::implies, py::arg("other"), docs::Stl_implies)
        .def("next", &Stl::next, py::arg("a"), docs::Stl_next)
        .def("finally_", &Stl::finally, py::arg("time"),
             "The formula holds at some time of the window")
        .def("globally", &Stl::globally, py::arg("time"), docs::Stl_globally)
        .def("until", &Stl::until, py::arg("other"), py::arg("time"), docs::Stl_until)
        .def("release", &Stl::release, py::arg("other"), py::arg("time"), docs::Stl_release)
        .def("isequal", &Stl::isequal, py::arg("other"), docs::Stl_isequal)
        // the queries on a formula
        .def("get_variables", &Stl::get_variables, docs::Stl_get_variables)
        .def(
            "get_times",
            [](const Stl &phi) {
                const StlTimes t = phi.get_times();
                return py::make_tuple(t.time_int, t.time_point);
            },
            docs::Stl_get_times)
        .def("maximum_time", &Stl::maximum_time, docs::Stl_maximum_time)
        .def("minimum_time", &Stl::minimum_time, docs::Stl_minimum_time)
        // the normal forms
        .def("desugar", &Stl::desugar, docs::Stl_desugar)
        .def("negation_normal_form", &Stl::negation_normal_form, docs::Stl_negation_normal_form)
        // the normal forms of the logic
        .def("eliminate_true_false", &Stl::eliminate_true_false, docs::Stl_eliminate_true_false)
        .def(
            "conjunctive_normal_form",
            [](const Stl &phi, bool nnf) {
                return phi.conjunctive_normal_form(nnf ? StlNnf::given : StlNnf::compute);
            },
            py::arg("nnf") = false, docs::Stl_conjunctive_normal_form)
        // the disjunctive form takes the same flag
        .def(
            "disjunctive_normal_form",
            [](const Stl &phi, bool nnf) {
                return phi.disjunctive_normal_form(nnf ? StlNnf::given : StlNnf::compute);
            },
            py::arg("nnf") = false, docs::Stl_disjunctive_normal_form)
        .def("assign_identifiers", &Stl::assign_identifiers, docs::Stl_assign_identifiers)
        .def("combine_next", &Stl::combine_next, docs::Stl_combine_next)
        .def("get_clauses", &Stl::get_clauses, py::arg("type") = "cnf", docs::Stl_get_clauses)
        // the trace checks: x is (m, n), one state per row, t the m times
        .def(
            "model_check_trace",
            [](const Stl &phi, const py::object &x, const std::vector<double> &t) {
                return phi.model_check_trace(matrix_of(x, "the states"), t);
            },
            py::arg("x"), py::arg("t"), docs::Stl_model_check_trace)
        .def(
            "robustness",
            [](const Stl &phi, const py::object &x, const std::vector<double> &t) {
                return phi.robustness(matrix_of(x, "the states"), t);
            },
            py::arg("x"), py::arg("t"), docs::Stl_robustness)
        // the predicates and the Python operators
        .def("is_predicate", &Stl::is_predicate, docs::Stl_is_predicate)
        .def("is_linear_predicate", &Stl::is_linear_predicate, docs::Stl_is_linear_predicate)
        .def("__and__", [](const Stl &a, const Stl &b) { return a.and_(b); })
        .def("__or__", [](const Stl &a, const Stl &b) { return a.or_(b); })
        .def("__invert__", [](const Stl &a) { return a.not_(); })
        .def("__eq__", &Stl::isequal)
        .def("__ne__", [](const Stl &a, const Stl &b) { return !a.isequal(b); })
        .def("__str__", &Stl::to_string)
        .def("__repr__", [](const Stl &phi) { return "Stl(" + phi.to_string() + ")"; });
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
