// bind_stl_interval - the Python binding of stl interval
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "global/python/bindings/bindings.h"

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::specification;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// StlInterval `infimum` for Python.
auto aux_stl_interval_infimum(const StlInterval &I) {
    const StlEndpoint e = I.infimum();
    return py::make_tuple(e.value, e.closed);
}

/// StlInterval `supremum` for Python.
auto aux_stl_interval_supremum(const StlInterval &I) {
    const StlEndpoint e = I.supremum();
    return py::make_tuple(e.value, e.closed);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The time intervals of signal temporal logic.
void bind_stl_interval(py::module_ &m) {
    // StlInterval ---------------------------------------------------------------------------------

    py::class_<StlInterval>(m, "StlInterval", docs::StlInterval)
        .def(py::init<>())
        .def(py::init<double>(), py::arg("x"))
        .def(py::init<double, double, bool>(), py::arg("lb"), py::arg("ub"),
             py::arg("closed") = true)
        .def(py::init<double, double, bool, bool>(), py::arg("lb"), py::arg("ub"), py::arg("lc"),
             py::arg("rc"))
        .def(py::init<const Interval &>(), py::arg("J"), docs::StlInterval_StlInterval_Interval)
        .def_static("empty", &StlInterval::empty, py::arg("n") = 1, docs::StlInterval_empty)
        .def_property_readonly("lower", &StlInterval::lower, docs::StlInterval_lower)
        .def_property_readonly("upper", &StlInterval::upper, docs::StlInterval_upper)
        .def_property_readonly("left_closed", &StlInterval::left_closed,
                               docs::StlInterval_left_closed)
        .def_property_readonly("right_closed", &StlInterval::right_closed,
                               docs::StlInterval_right_closed)
        .def_property_readonly("is_empty_object", &StlInterval::is_empty_object,
                               docs::StlInterval_is_empty_object)
        .def("dim", &StlInterval::dim, docs::StlInterval_dim)
        .def("infimum", &aux_stl_interval_infimum, docs::StlInterval_infimum)
        .def("supremum", &aux_stl_interval_supremum, docs::StlInterval_supremum)
        .def(
            "interval", [](const StlInterval &I) { return py::cast(I.interval()); },
            docs::StlInterval_interval)
        .def("and_", &StlInterval::and_, py::arg("other"), docs::StlInterval_and_)
        .def("plus", py::overload_cast<const StlInterval &>(&StlInterval::plus, py::const_),
             py::arg("other"), docs::StlInterval_plus_StlInterval)
        .def("plus", py::overload_cast<double>(&StlInterval::plus, py::const_), py::arg("c"),
             docs::StlInterval_plus_double)
        .def("plus", py::overload_cast<const Interval &>(&StlInterval::plus, py::const_),
             py::arg("J"), docs::StlInterval_plus_Interval)
        .def("minus", py::overload_cast<const StlInterval &>(&StlInterval::minus, py::const_),
             py::arg("other"), docs::StlInterval_minus_StlInterval)
        .def("minus", py::overload_cast<double>(&StlInterval::minus, py::const_), py::arg("c"),
             docs::StlInterval_minus_double)
        .def("minus", py::overload_cast<const Interval &>(&StlInterval::minus, py::const_),
             py::arg("J"), docs::StlInterval_minus_Interval)
        .def("minkowski_difference", &StlInterval::minkowski_difference, py::arg("sub"),
             py::arg("type") = "exact", docs::StlInterval_minkowski_difference)
        .def("left_closure", &StlInterval::left_closure, docs::StlInterval_left_closure)
        .def("right_closure", &StlInterval::right_closure, docs::StlInterval_right_closure)
        .def("to_left", &StlInterval::to_left, docs::StlInterval_to_left)
        .def("to_right", &StlInterval::to_right, docs::StlInterval_to_right)
        .def("contains", py::overload_cast<double, Tol>(&StlInterval::contains, py::const_),
             py::arg("t"), py::arg("tol") = py::none(), docs::StlInterval_contains_double_Tol)
        .def("contains",
             py::overload_cast<const StlInterval &, Tol>(&StlInterval::contains, py::const_),
             py::arg("S"), py::arg("tol") = py::none(), docs::StlInterval_contains_StlInterval_Tol)
        .def("isequal", &StlInterval::isequal, py::arg("other"), py::arg("tol") = py::none(),
             docs::StlInterval_isequal)
        .def("representsa", &StlInterval::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::StlInterval_representsa)
        .def("__eq__", [](const StlInterval &a, const StlInterval &b) { return a.isequal(b); })
        .def("__ne__", [](const StlInterval &a, const StlInterval &b) { return !a.isequal(b); })
        .def("__repr__", [](const StlInterval &I) { return "StlInterval" + I.to_string(); });
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
