// bind_mat_zonotope - the Python binding of mat zonotope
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

/// The matrix exponential of a matrix zonotope (Zonotope.matrix): overloads in cora.mat_exp.
void bind_mat_zonotope(py::module_ &parent) {
    py::module_ m = parent.attr("mat_exp").cast<py::module_>();
    using mat_exp::ExpmOneParamResult;
    using mat_exp::ZonotopeExpmMixedResult;
    // the result of the two-part series
    py::class_<ZonotopeExpmMixedResult>(m, "ZonotopeExpmMixedResult",
                                        "The result of mat_exp.expm_mixed of a matrix zonotope")
        .def_readonly("enclosure", &ZonotopeExpmMixedResult::enclosure,
                      "The terms to the intermediate order, a matrix zonotope")
        .def_readonly("enclosure_rest", &ZonotopeExpmMixedResult::enclosure_rest,
                      "The rest of the series, an interval matrix")
        .def_readonly("powers", &ZonotopeExpmMixedResult::powers,
                      "The powers of orders 1 to intermediate_order")
        .def_readonly("powers2", &ZonotopeExpmMixedResult::powers2, "The powers of the second part")
        .def_readonly("remainder", &ZonotopeExpmMixedResult::remainder, "The remainder box");
    // the result of the one-parameter exponential
    py::class_<ExpmOneParamResult>(m, "ExpmOneParamResult", "The result of mat_exp.expm_one_param")
        .def_readonly("enclosure", &ExpmOneParamResult::enclosure,
                      "The matrix zonotope of the Taylor terms")
        .def_readonly("remainder", &ExpmOneParamResult::remainder, "The remainder box, to be added")
        .def_readonly("powers", &ExpmOneParamResult::powers,
                      "The powers of r M, powers[k] of order k + 1")
        .def_readonly("constant_input", &ExpmOneParamResult::constant_input,
                      "With an input, the zonotope of its terms, else None");
    // the series of a matrix zonotope
    using ZonotopePair = std::pair<Zonotope, Zonotope> (*)(const Zonotope &, double);
    m.def("dependent_terms", static_cast<ZonotopePair>(&mat_exp::dependent_terms), py::arg("A"),
          py::arg("r"), "(r^2 A^2, I + A r + A^2 r^2 / 2) of a matrix zonotope");
    m.def("matrix_power", &mat_exp::matrix_power, py::arg("A"), py::arg("exponent"),
          "The power A^k of a square matrix zonotope (the identity for 0)");
    m.def(
        "powers",
        [](const Zonotope &A, int64_t max_order, std::optional<int64_t> initial_order,
           const std::optional<Zonotope> &initial_power) {
            if (initial_order.has_value() != initial_power.has_value())
                CORA_FAIL(Error::wrong_value,
                          "powers: give initial_order and initial_power together");
            if (initial_order) return mat_exp::powers(A, max_order, *initial_order, *initial_power);
            return mat_exp::powers(A, max_order);
        },
        py::arg("A"), py::arg("max_order"), py::arg("initial_order") = py::none(),
        py::arg("initial_power") = py::none(),
        "The powers of a matrix zonotope from initial_order (default 1) to max_order");
    // the enclosures of the exponential
    m.def("expm", py::overload_cast<const Zonotope &, int64_t>(&mat_exp::expm), py::arg("A"),
          py::arg("max_order") = 10, "The enclosure of exp(M) over a matrix zonotope");
    m.def("expm_independent",
          py::overload_cast<const Zonotope &, int64_t>(&mat_exp::expm_independent), py::arg("A"),
          py::arg("max_order"), "The enclosure of exp(M) with every power on its own");
    using Mixed = ZonotopeExpmMixedResult (*)(const Zonotope &, double, int64_t, int64_t);
    m.def("expm_mixed", static_cast<Mixed>(&mat_exp::expm_mixed), py::arg("A"), py::arg("r"),
          py::arg("intermediate_order"), py::arg("max_order"),
          "The series of a matrix zonotope in two parts, up to and beyond intermediate_order");
    using IndMixed = ZonotopeExpmMixedResult (*)(const Zonotope &, int64_t, int64_t);
    m.def("expm_independent_mixed", static_cast<IndMixed>(&mat_exp::expm_independent_mixed),
          py::arg("A"), py::arg("intermediate_order"), py::arg("max_order"),
          "The independent-power series of a matrix zonotope in two parts");
    m.def(
        "expm_one_param",
        [](const Zonotope &A, double r, int64_t max_order, const py::object &u_trans) {
            if (u_trans.is_none()) return mat_exp::expm_one_param(A, r, max_order);
            if (py::isinstance<Zonotope>(u_trans))
                return mat_exp::expm_one_param(A, r, max_order, py::cast<Zonotope>(u_trans));
            const Tensor u = point_of(u_trans, "u_trans"); // the zonotope (u, 0)
            return mat_exp::expm_one_param(A, r, max_order,
                                           Zonotope(u, u.zeros_like({0, u.shape().back()})));
        },
        py::arg("A"), py::arg("r"), py::arg("max_order"), py::arg("u_trans") = py::none(),
        "The Taylor series of exp(M r) for the matrices C + b G of a set with one generator, "
        "with the terms of an input u_trans (a zonotope with one generator or a vector)");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
