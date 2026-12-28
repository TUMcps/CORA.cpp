// bind_zoo - the Python binding of zoo
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zoo/zoo.h"
#include "global/python/bindings/bindings.h"

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Zoo `members` for Python: a dict from the methods to the intervals and models.
py::dict aux_members(const Zoo &Z) {
    py::dict out;
    for (const Zoo::Member &m : Z.members()) {
        out[py::str(m.method)] = py::cast(m.object);
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

void bind_zoo(py::module_ &m) {
    py::class_<Zoo> cls(m, "Zoo", docs::Zoo);
    m.attr("Zoo").attr("__array_ufunc__") = py::none();


    // Construction --------------------------------------------------------------------------------

    cls.def_static("from_interval", &Zoo::from_interval, py::arg("I"), py::arg("methods"),
                   py::arg("max_order") = Taylm::kDefaultMaxOrder,
                   py::arg("eps") = Taylm::kDefaultEps, docs::Zoo_from_interval)
        .def_property_readonly("methods", &Zoo::methods, docs::Zoo_methods);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly("members", &aux_members, docs::Zoo_members)
        .def_property_readonly("eps", &Zoo::eps, docs::Zoo_eps)
        .def("acos", &Zoo::acos, docs::Zoo_acos)
        .def("asin", &Zoo::asin, docs::Zoo_asin)
        .def("atan", &Zoo::atan, docs::Zoo_atan)
        .def("cos", &Zoo::cos, docs::Zoo_cos)
        .def("cosh", &Zoo::cosh, docs::Zoo_cosh)
        .def("exp", &Zoo::exp, docs::Zoo_exp)
        .def("log", &Zoo::log, docs::Zoo_log)
        .def("sin", &Zoo::sin, docs::Zoo_sin)
        .def("sinh", &Zoo::sinh, docs::Zoo_sinh)
        .def("tan", &Zoo::tan, docs::Zoo_tan)
        .def("tanh", &Zoo::tanh, docs::Zoo_tanh);


    // Conversions ---------------------------------------------------------------------------------

    cls.def("interval", &Zoo::interval, docs::Zoo_interval);


    // Operations ----------------------------------------------------------------------------------

    cls.def("sqrt", &Zoo::sqrt, docs::Zoo_sqrt)
        .def_static("evaluate", &Zoo::evaluate, py::arg("f"), py::arg("x"), docs::Zoo_evaluate)
        .def("power", &Zoo::power, py::arg("n"), docs::Zoo_power)
        .def("__pow__", &Zoo::power, py::arg("n"))
        .def("uminus", &Zoo::uminus, docs::Zoo_uminus)
        .def("__neg__", [](const Zoo &a) { return -a; })
        .def("plus", py::overload_cast<const Zoo &>(&Zoo::plus, py::const_), py::arg("S"),
             docs::Zoo_plus_Zoo)
        .def("__add__", [](const Zoo &a, const Zoo &s) { return a.plus(s); })
        .def("plus", py::overload_cast<double>(&Zoo::plus, py::const_), py::arg("s"),
             docs::Zoo_plus_double)
        .def("__add__", [](const Zoo &a, double s) { return a.plus(s); })
        .def("plus", py::overload_cast<const Interval &>(&Zoo::plus, py::const_), py::arg("I"),
             docs::Zoo_plus_Interval)
        .def("__add__", [](const Zoo &a, const Interval &s) { return a.plus(s); })
        .def("minus", py::overload_cast<const Zoo &>(&Zoo::minus, py::const_), py::arg("S"),
             docs::Zoo_minus_Zoo)
        .def("__sub__", [](const Zoo &a, const Zoo &s) { return a.minus(s); })
        .def("minus", py::overload_cast<double>(&Zoo::minus, py::const_), py::arg("s"),
             docs::Zoo_minus_double)
        .def("__sub__", [](const Zoo &a, double s) { return a.minus(s); })
        .def("minus", py::overload_cast<const Interval &>(&Zoo::minus, py::const_), py::arg("I"),
             docs::Zoo_minus_Interval)
        .def("__sub__", [](const Zoo &a, const Interval &s) { return a.minus(s); })
        .def("times", py::overload_cast<const Zoo &>(&Zoo::times, py::const_), py::arg("S"),
             docs::Zoo_times_Zoo)
        .def("__mul__", [](const Zoo &a, const Zoo &s) { return a.times(s); })
        .def("times", py::overload_cast<double>(&Zoo::times, py::const_), py::arg("s"),
             docs::Zoo_times_double)
        .def("__mul__", [](const Zoo &a, double s) { return a.times(s); })
        .def("times", py::overload_cast<const Interval &>(&Zoo::times, py::const_), py::arg("I"),
             docs::Zoo_times_Interval)
        .def("__mul__", [](const Zoo &a, const Interval &s) { return a.times(s); })
        .def("rdivide", py::overload_cast<const Zoo &>(&Zoo::rdivide, py::const_), py::arg("S"),
             docs::Zoo_rdivide_Zoo)
        .def("__truediv__", [](const Zoo &a, const Zoo &s) { return a.rdivide(s); })
        .def("rdivide", py::overload_cast<double>(&Zoo::rdivide, py::const_), py::arg("s"),
             docs::Zoo_rdivide_double)
        .def("__truediv__", [](const Zoo &a, double s) { return a.rdivide(s); })
        .def("rdivide", py::overload_cast<const Interval &>(&Zoo::rdivide, py::const_),
             py::arg("I"), docs::Zoo_rdivide_Interval)
        .def("__truediv__", [](const Zoo &a, const Interval &s) { return a.rdivide(s); })
        .def("__radd__", [](const Zoo &a, double s) { return a.plus(s); })
        .def("__rmul__", [](const Zoo &a, double s) { return a.times(s); })
        .def("__rsub__", [](const Zoo &a, double s) { return a.uminus().plus(s); })
        .def("__rtruediv__", [](const Zoo &a, double s) { return Zoo::rdivide(s, a); })
        .def_static("rdivide_of", py::overload_cast<double, const Zoo &>(&Zoo::rdivide),
                    py::arg("s"), py::arg("S"), docs::Zoo_rdivide_double_Zoo);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
