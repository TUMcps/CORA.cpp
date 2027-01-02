// bind_taylm - the Python binding of taylm
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/methods.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/taylm/methods.h"
#include "cora/sets/taylm/taylm.h"
#include "global/python/bindings/bind_methods.h"
#include "global/python/bindings/bindings.h"

#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Taylm `vertices` for Python.
auto aux_vertices(const std::vector<Taylm> &T) { return values(Taylm::vertices(T)); }

/// Taylm `bounds` for Python.
auto aux_bounds(const Taylm &t) {
    const auto b = t.bounds();
    return std::make_pair(b[0], b[1]);
}

/// Taylm `remainder` for Python: the pair (lo, hi).
auto aux_remainder(const Taylm &t) {
    const auto r = t.remainder();
    return std::make_pair(r[0], r[1]);
}

/// Taylm `get_coef` for Python: a dict from the exponent tuples to the coefficients.
py::dict aux_get_coef(const Taylm &t) {
    py::dict out;
    for (const auto &[m, c] : t.get_coef()) {
        out[py::tuple(py::cast(m))] = c;
    }
    return out;
}

/// Taylm `support_function` for Python.
auto aux_support_function(const std::vector<Taylm> &T, const py::object &dir,
                          const std::string &type) {
    return Taylm::support_function(T, point_of(dir, "dir"), type);
}

Interval aux_interval_by(const Taylm &T, const py::function &method, double eps) {
    const auto given = given_method(sets::methods::taylm_interval(), method);
    return T.interval(kGiven, eps);
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_taylm(py::module_ &m) {
    py::class_<Taylm> cls(m, "Taylm", docs::Taylm);
    m.attr("Taylm").attr("__array_ufunc__") = py::none();
    def_display(cls);


    // Construction --------------------------------------------------------------------------------

    cls.def_static("constant", &Taylm::constant, py::arg("c"), py::arg("vars"),
                   py::arg("max_order") = Taylm::kDefaultMaxOrder, docs::Taylm_constant)
        .def_static("from_range", &Taylm::from_range, py::arg("lo"), py::arg("hi"), py::arg("vars"),
                    py::arg("max_order") = Taylm::kDefaultMaxOrder, docs::Taylm_from_range);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly("num_vars", &Taylm::num_vars, docs::Taylm_num_vars)
        .def_property_readonly("max_order", &Taylm::max_order, docs::Taylm_max_order)
        .def("get_coef", &aux_get_coef, docs::Taylm_get_coef)
        .def_property_readonly("remainder", &aux_remainder, docs::Taylm_remainder);


    // Conversions ---------------------------------------------------------------------------------

    cls.def("bounds", &aux_bounds, docs::Taylm_bounds)
        .def_static("con_poly_zono", &Taylm::con_poly_zono, py::arg("T"), docs::Taylm_con_poly_zono)
        .def("interval", &Taylm::interval, py::arg("method") = "int",
             py::arg("eps") = Taylm::kDefaultEps, docs::Taylm_interval)
        .def("interval", &aux_interval_by, py::arg("method"), py::arg("eps") = Taylm::kDefaultEps,
             docs::Taylm_interval)
        .def_static("poly_zonotope", &Taylm::poly_zonotope, py::arg("T"),
                    docs::Taylm_poly_zonotope);


    // Operations ----------------------------------------------------------------------------------

    cls.def("acos", &Taylm::acos, docs::Taylm_acos)
        .def_static("affine", &Taylm::affine, py::arg("I"), docs::Taylm_affine)
        .def_static("generate_random", &Taylm::generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), docs::Taylm_generate_random)
        .def_static("vertices", &aux_vertices, py::arg("T"), docs::Taylm_vertices)
        .def("asin", &Taylm::asin, docs::Taylm_asin)
        .def("atan", &Taylm::atan, docs::Taylm_atan)
        .def("cos", &Taylm::cos, docs::Taylm_cos)
        .def("cosh", &Taylm::cosh, docs::Taylm_cosh)
        .def_static("det", &Taylm::det, py::arg("A"), docs::Taylm_det)
        .def_static("evaluate", &Taylm::evaluate, py::arg("f"), py::arg("x"), docs::Taylm_evaluate)
        .def("exp", &Taylm::exp, docs::Taylm_exp)
        .def_static("from_interval", &Taylm::from_interval, py::arg("I"),
                    py::arg("max_order") = Taylm::kDefaultMaxOrder, docs::Taylm_from_interval)
        .def_static("from_zonotope", &Taylm::from_zonotope, py::arg("Z"),
                    py::arg("max_order") = Taylm::kDefaultMaxOrder, docs::Taylm_from_zonotope)
        .def_static("from_poly_zonotope", &Taylm::from_poly_zonotope, py::arg("pz"),
                    py::arg("max_order") = Taylm::kDefaultMaxOrder, docs::Taylm_from_poly_zonotope)
        .def("get_syms", &Taylm::get_syms, docs::Taylm_get_syms)
        .def("log", &Taylm::log, docs::Taylm_log)
        .def("plus", py::overload_cast<const Taylm &>(&Taylm::plus, py::const_), py::arg("S"),
             docs::Taylm_plus_Taylm)
        .def("plus", py::overload_cast<double>(&Taylm::plus, py::const_), py::arg("s"),
             docs::Taylm_plus_double)
        .def("__add__", [](const Taylm &a, const Taylm &b) { return a + b; })
        .def("__add__", [](const Taylm &a, double s) { return a.plus(s); })
        .def("__radd__", [](const Taylm &a, double s) { return a.plus(s); })
        .def("minus", py::overload_cast<const Taylm &>(&Taylm::minus, py::const_), py::arg("S"),
             docs::Taylm_minus_Taylm)
        .def("minus", py::overload_cast<double>(&Taylm::minus, py::const_), py::arg("s"),
             docs::Taylm_minus_double)
        .def("__sub__", [](const Taylm &a, const Taylm &b) { return a - b; })
        .def("__sub__", [](const Taylm &a, double s) { return a.minus(s); })
        .def("__rsub__", [](const Taylm &a, double s) { return a.uminus().plus(s); })
        .def("uminus", &Taylm::uminus, docs::Taylm_uminus)
        .def("__neg__", [](const Taylm &a) { return -a; })
        .def("power", py::overload_cast<int>(&Taylm::power, py::const_), py::arg("n"),
             docs::Taylm_power_int)
        .def("power", py::overload_cast<double>(&Taylm::power, py::const_), py::arg("exponent"),
             docs::Taylm_power_double)
        .def("__pow__", py::overload_cast<int>(&Taylm::power, py::const_), py::arg("n"))
        .def("__pow__", py::overload_cast<double>(&Taylm::power, py::const_), py::arg("exponent"))
        .def_static("prod", &Taylm::prod, py::arg("T"), docs::Taylm_prod)
        .def("rdivide", py::overload_cast<const Taylm &>(&Taylm::rdivide, py::const_), py::arg("S"),
             docs::Taylm_rdivide_Taylm)
        .def("rdivide", py::overload_cast<double>(&Taylm::rdivide, py::const_), py::arg("s"),
             docs::Taylm_rdivide_double)
        .def_static("rdivide_of", py::overload_cast<double, const Taylm &>(&Taylm::rdivide),
                    py::arg("s"), py::arg("S"), docs::Taylm_rdivide_double_Taylm)
        .def("__truediv__", [](const Taylm &a, const Taylm &b) { return a / b; })
        .def("__truediv__", [](const Taylm &a, double s) { return a / s; })
        .def("__rtruediv__", [](const Taylm &a, double s) { return s / a; })
        .def("reexpand", &Taylm::reexpand, py::arg("I"), docs::Taylm_reexpand)
        .def("sin", &Taylm::sin, docs::Taylm_sin)
        .def("sinh", &Taylm::sinh, docs::Taylm_sinh)
        .def("sqrt", &Taylm::sqrt, docs::Taylm_sqrt)
        .def_static("sum", &Taylm::sum, py::arg("T"), docs::Taylm_sum)
        .def_static("empty", &Taylm::empty, py::arg("n"), docs::Taylm_empty)
        .def_static("representsa", &Taylm::representsa, py::arg("T"), py::arg("type"),
                    py::arg("tol") = py::none(), docs::Taylm_representsa)
        .def_static("support_function", &aux_support_function, py::arg("T"), py::arg("dir"),
                    py::arg("type") = "upper", docs::Taylm_support_function)
        .def("tan", &Taylm::tan, docs::Taylm_tan)
        .def("tanh", &Taylm::tanh, docs::Taylm_tanh)
        .def("times", py::overload_cast<const Taylm &>(&Taylm::times, py::const_), py::arg("S"),
             docs::Taylm_times_Taylm)
        .def("times", py::overload_cast<double>(&Taylm::times, py::const_), py::arg("s"),
             docs::Taylm_times_double)
        .def("__mul__", [](const Taylm &a, const Taylm &b) { return a * b; })
        .def("__mul__", [](const Taylm &a, double s) { return a.times(s); })
        .def("__rmul__", [](const Taylm &a, double s) { return a.times(s); })
        .def_static("trace", &Taylm::trace, py::arg("A"), docs::Taylm_trace)
        .def_static("mrdivide", &Taylm::mrdivide, py::arg("A"), py::arg("B"), docs::Taylm_mrdivide);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
