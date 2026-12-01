// bind_stl_interval - the Python binding of stl interval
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


// ===========================================  MAIN  =========================================== //

/// The time intervals of signal temporal logic.
void bind_stl_interval(py::module_ &m) {
    py::class_<StlInterval>(m, "StlInterval",
                            "A time interval [lb, ub] with open or closed ends, or the empty one")
        .def(py::init<>())
        .def(py::init<double>(), py::arg("x"))
        .def(py::init<double, double, bool>(), py::arg("lb"), py::arg("ub"),
             py::arg("closed") = true)
        .def(py::init<double, double, bool, bool>(), py::arg("lb"), py::arg("ub"), py::arg("lc"),
             py::arg("rc"))
        .def_static("empty", &StlInterval::empty, py::arg("n") = 1, "The empty interval")
        // the bounds and the ends
        .def_property_readonly("lower", &StlInterval::lower, "The lower bound")
        .def_property_readonly("upper", &StlInterval::upper, "The upper bound (may be inf)")
        .def_property_readonly("left_closed", &StlInterval::left_closed,
                               "Whether the lower bound is in the interval")
        .def_property_readonly("right_closed", &StlInterval::right_closed,
                               "Whether the upper bound is in the interval")
        .def_property_readonly("is_empty_object", &StlInterval::is_empty_object,
                               "Whether it is the empty interval")
        // the bounds as numbers
        .def("dim", &StlInterval::dim, "Always 1")
        .def(
            "infimum",
            [](const StlInterval &I) {
                const StlEndpoint e = I.infimum();
                return py::make_tuple(e.value, e.closed);
            },
            "The lower bound and whether it belongs to the interval")
        .def(
            "supremum",
            [](const StlInterval &I) {
                const StlEndpoint e = I.supremum();
                return py::make_tuple(e.value, e.closed);
            },
            "The upper bound and whether it belongs to the interval")
        .def(
            "interval", [](const StlInterval &I) { return py::cast(I.interval()); },
            "The closed Interval of the bounds")
        // the operations
        .def("and_", &StlInterval::and_, py::arg("other"), "The intersection")
        .def("plus", py::overload_cast<const StlInterval &>(&StlInterval::plus, py::const_),
             py::arg("other"), "The sum of the times")
        .def("plus", py::overload_cast<double>(&StlInterval::plus, py::const_), py::arg("c"),
             "The times moved by c")
        .def("plus", py::overload_cast<const Interval &>(&StlInterval::plus, py::const_),
             py::arg("J"), "The bounds moved by an Interval")
        .def("minus", py::overload_cast<const StlInterval &>(&StlInterval::minus, py::const_),
             py::arg("other"), "The differences of the times, clamped at 0")
        .def("minus", py::overload_cast<double>(&StlInterval::minus, py::const_), py::arg("c"),
             "The times moved down by c, clamped at 0")
        .def("minus", py::overload_cast<const Interval &>(&StlInterval::minus, py::const_),
             py::arg("J"), "The times moved down by an Interval, clamped at 0")
        // the Minkowski difference, closures and the halves of the time axis
        .def("minkowski_difference", &StlInterval::minkowski_difference, py::arg("sub"),
             py::arg("type") = "exact", "The Minkowski difference; type 'exact' or 'inner'")
        .def("left_closure", &StlInterval::left_closure, "Its lower end closed")
        .def("right_closure", &StlInterval::right_closure, "Its upper end closed")
        .def("to_left", &StlInterval::to_left, "The times from 0 up to its start")
        .def("to_right", &StlInterval::to_right, "The times after its end")
        // the comparisons
        .def("contains", py::overload_cast<double, Tol>(&StlInterval::contains, py::const_),
             py::arg("t"), py::arg("tol") = py::none(), "Whether the time t lies in it")
        .def("contains",
             py::overload_cast<const StlInterval &, Tol>(&StlInterval::contains, py::const_),
             py::arg("S"), py::arg("tol") = py::none(), "Whether the interval S lies in it")
        .def("isequal", &StlInterval::isequal, py::arg("other"), py::arg("tol") = py::none(),
             "Whether the intervals are equal up to tol")
        .def("representsa", &StlInterval::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether it is a set of the type 'emptySet', 'stlInterval', 'point' or 'origin'")
        .def("__eq__", [](const StlInterval &a, const StlInterval &b) { return a.isequal(b); })
        .def("__ne__", [](const StlInterval &a, const StlInterval &b) { return !a.isequal(b); })
        .def("__repr__", [](const StlInterval &I) { return "StlInterval" + I.to_string(); });
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
