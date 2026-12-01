// bind_mat_exp - the Python binding of mat exp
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

/// The series of mat_exp.expm as the object Python reads: the enclosure, the powers, their first
/// order and the remainder; and the two parts of expm_mixed.
void bind_expm_results(py::module_ &m) {
    using mat_exp::ExpmMixedResult;
    using mat_exp::ExpmResult;
    py::class_<ExpmResult>(m, "ExpmResult", "The result of mat_exp.expm")
        .def_readonly("enclosure", &ExpmResult::enclosure, "The enclosure of the series")
        .def_readonly("powers", &ExpmResult::powers,
                      "The powers of A that were multiplied, from first_order on")
        .def_readonly("first_order", &ExpmResult::first_order, "The order of powers[0]")
        .def_readonly("remainder", &ExpmResult::remainder, "The remainder box");
    py::class_<ExpmMixedResult>(m, "ExpmMixedResult", "The result of mat_exp.expm_mixed")
        .def_readonly("enclosure", &ExpmMixedResult::enclosure,
                      "The sum of the terms to the intermediate order")
        .def_readonly("enclosure_rest", &ExpmMixedResult::enclosure_rest, "The rest of the series")
        .def_readonly("powers", &ExpmMixedResult::powers,
                      "The powers of orders 1 to intermediate_order")
        .def_readonly("powers2", &ExpmMixedResult::powers2, "The powers of the second part")
        .def_readonly("remainder", &ExpmMixedResult::remainder, "The remainder box");
}

/// An optional initial order and power, given together or not at all.
bool initial_given(const std::optional<int64_t> &order, const std::optional<Interval> &power,
                   const char *what) {
    if (order.has_value() != power.has_value())
        CORA_FAIL(Error::wrong_value,
                  std::string(what) + ": give initial_order and initial_power together");
    return order.has_value();
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The matrix exponential of an interval matrix: the submodule cora.mat_exp.
void bind_mat_exp(py::module_ &parent) {
    // the submodule and the types of its results
    py::module_ m = parent.def_submodule(
        "mat_exp", "The matrix exponential of an interval matrix (an Interval of matrix bounds)");
    bind_expm_results(m);
    using Opt = std::optional<int64_t>;
    using OptI = std::optional<Interval>;
    using IntervalPair = std::pair<Interval, Interval> (*)(const Interval &, double);
    m.def("dependent_terms", static_cast<IntervalPair>(&mat_exp::dependent_terms), py::arg("A"),
          py::arg("r"),
          "(r^2 A^2, I + A r + A^2 r^2 / 2): the exact square and the second-order terms");
    m.def("exponential_remainder", &mat_exp::exponential_remainder, py::arg("A"),
          py::arg("max_order"), "The remainder box of the Taylor series of the matrix exponential");
    // the powers and the series, each with an optional start
    m.def(
        "powers",
        [](const Interval &A, int64_t max_order, Opt initial_order, const OptI &initial_power) {
            if (initial_given(initial_order, initial_power, "powers"))
                return mat_exp::powers(A, max_order, *initial_order, *initial_power);
            return mat_exp::powers(A, max_order);
        },
        py::arg("A"), py::arg("max_order"), py::arg("initial_order") = py::none(),
        py::arg("initial_power") = py::none(),
        "The powers from order initial_order (default 1) to max_order, each times A from the "
        "right");
    // the enclosures of the exponential
    m.def(
        "expm",
        [](const Interval &A, int64_t max_order, std::optional<double> r, Opt initial_order,
           const OptI &initial_power) {
            if (initial_given(initial_order, initial_power, "expm"))
                return mat_exp::expm(A, r.value_or(1.0), max_order, *initial_order, *initial_power);
            return r ? mat_exp::expm(A, *r, max_order) : mat_exp::expm(A, max_order);
        },
        py::arg("A"), py::arg("max_order") = 10, py::arg("r") = py::none(),
        py::arg("initial_order") = py::none(), py::arg("initial_power") = py::none(),
        "The enclosure of exp(M) over the set: the series to max_order with the dependent terms");
    // every power on its own, without the dependent terms
    m.def(
        "expm_independent",
        [](const Interval &A, int64_t max_order, Opt initial_order, const OptI &initial_power) {
            if (initial_given(initial_order, initial_power, "expm_independent"))
                return mat_exp::expm_independent(A, max_order, *initial_order, *initial_power);
            return mat_exp::expm_independent(A, max_order);
        },
        py::arg("A"), py::arg("max_order"), py::arg("initial_order") = py::none(),
        py::arg("initial_power") = py::none(),
        "The enclosure of exp(M) with every power evaluated independently");
    using Mixed = mat_exp::ExpmMixedResult (*)(const Interval &, double, int64_t, int64_t);
    m.def("expm_mixed", static_cast<Mixed>(&mat_exp::expm_mixed), py::arg("A"), py::arg("r"),
          py::arg("intermediate_order"), py::arg("max_order"),
          "The series in two parts, up to and beyond intermediate_order");
    using IndMixed = mat_exp::ExpmMixedResult (*)(const Interval &, int64_t, int64_t);
    m.def("expm_independent_mixed", static_cast<IndMixed>(&mat_exp::expm_independent_mixed),
          py::arg("A"), py::arg("intermediate_order"), py::arg("max_order"),
          "The independent-power series in two parts, up to and beyond intermediate_order");
    // CORA's other algorithms and bounds
    m.def("expm_taylor_horner_scaling", &mat_exp::expm_taylor_horner_scaling, py::arg("A"),
          py::arg("max_order"), py::arg("style"), py::arg("scaling_exponent") = 1,
          "The exponential by the Taylor series (style 0), Horner (1) or scaling and squaring (2); "
          "None where the series does not converge");
    m.def("expm_different_algorithms", &mat_exp::expm_different_algorithms, py::arg("A"),
          py::arg("max_order"), py::arg("style"), py::arg("scaling_exponent") = 1,
          "As expm_taylor_horner_scaling, and style 4: expm at the step 1");
    m.def(
        "expm_norm_infinity",
        [](const Interval &A, double t) { return values(mat_exp::expm_norm_infinity(A, t)); },
        py::arg("A"), py::arg("t"), "CORA's closed-form bound of the exponential's remainder norm");
    m.def(
        "expm_absolute_bound",
        [](const Interval &A, double t) { return matrix(mat_exp::expm_absolute_bound(A, t)); },
        py::arg("A"), py::arg("t"), "CORA's matrix bound of the absolute value of the exponential");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
