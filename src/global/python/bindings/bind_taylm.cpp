// bind_taylm - the Python binding of taylm
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/python/bindings/bindings.h"

#include <utility>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat


// ===========================================  MAIN  =========================================== //

void bind_taylm(py::module_ &m) {
    py::class_<Taylm>(m, "Taylm", docs::Taylm)
        // the factories, one model per coordinate
        .def_static("constant", &Taylm::constant, py::arg("c"), py::arg("vars"),
                    py::arg("max_order") = Taylm::kDefaultMaxOrder, docs::Taylm_constant)
        .def_static("from_interval", &Taylm::from_interval, py::arg("I"),
                    py::arg("max_order") = Taylm::kDefaultMaxOrder, docs::Taylm_from_interval)
        .def_static("from_zonotope", &Taylm::from_zonotope, py::arg("Z"),
                    py::arg("max_order") = Taylm::kDefaultMaxOrder, docs::Taylm_from_zonotope)
        .def_static("from_range", &Taylm::from_range, py::arg("lo"), py::arg("hi"), py::arg("vars"),
                    py::arg("max_order") = Taylm::kDefaultMaxOrder, docs::Taylm_from_range)
        // an expression on models, and the data of a model
        .def_static("evaluate", &Taylm::evaluate, py::arg("f"), py::arg("x"), docs::Taylm_evaluate)
        .def_property_readonly("num_vars", &Taylm::num_vars, docs::Taylm_num_vars)
        .def_property_readonly("max_order", &Taylm::max_order, docs::Taylm_max_order)
        // the range and the arithmetic
        .def(
            "bounds",
            [](const Taylm &t) {
                const auto b = t.bounds();
                return std::make_pair(b[0], b[1]);
            },
            docs::Taylm_bounds)
        .def("interval", &Taylm::interval, docs::Taylm_interval)
        .def("plus", py::overload_cast<const Taylm &>(&Taylm::plus, py::const_), py::arg("S"),
             docs::Taylm_plus)
        .def("plus", py::overload_cast<double>(&Taylm::plus, py::const_), py::arg("s"),
             docs::Taylm_plus_2)
        .def("minus", py::overload_cast<const Taylm &>(&Taylm::minus, py::const_), py::arg("S"),
             docs::Taylm_minus)
        .def("minus", py::overload_cast<double>(&Taylm::minus, py::const_), py::arg("s"),
             docs::Taylm_minus_2)
        // products, powers and the operators
        .def("times", py::overload_cast<const Taylm &>(&Taylm::times, py::const_), py::arg("S"),
             docs::Taylm_times)
        .def("times", py::overload_cast<double>(&Taylm::times, py::const_), py::arg("s"),
             docs::Taylm_times_2)
        .def("power", &Taylm::power, py::arg("n"), docs::Taylm_power)
        .def("uminus", &Taylm::uminus, docs::Taylm_uminus)
        .def("__add__", [](const Taylm &a, const Taylm &b) { return a + b; })
        .def("__sub__", [](const Taylm &a, const Taylm &b) { return a - b; })
        .def("__mul__", [](const Taylm &a, const Taylm &b) { return a * b; })
        .def("__neg__", [](const Taylm &a) { return -a; })
        .def("__pow__", &Taylm::power, py::arg("n"))
        // a number from either side, as NumPy's scalars
        .def("__add__", [](const Taylm &a, double s) { return a.plus(s); })
        .def("__radd__", [](const Taylm &a, double s) { return a.plus(s); })
        .def("__sub__", [](const Taylm &a, double s) { return a.minus(s); })
        .def("__rsub__", [](const Taylm &a, double s) { return a.uminus().plus(s); })
        .def("__mul__", [](const Taylm &a, double s) { return a.times(s); })
        .def("__rmul__", [](const Taylm &a, double s) { return a.times(s); });
    // numpy defers to the operators above instead of making an object array
    m.attr("Taylm").attr("__array_ufunc__") = py::none();
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
