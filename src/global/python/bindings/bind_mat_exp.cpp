// bind_mat_exp - the Python binding of mat exp
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <utility>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;
using Opt = std::optional<int64_t>;
using OptI = std::optional<Interval>;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The series of mat_exp.expm as the object Python reads: the enclosure, the powers, their first
/// order and the remainder; and the two parts of expm_mixed.
void bind_expm_results(py::module_ &m) {
    using mat_exp::ExpmMixedResult;
    using mat_exp::ExpmResult;


    // ExpmResult ----------------------------------------------------------------------------------

    py::class_<ExpmResult>(m, "ExpmResult", docs::ExpmResult)
        .def_readonly("enclosure", &ExpmResult::enclosure, docs::ExpmResult_enclosure)
        .def_readonly("powers", &ExpmResult::powers, docs::ExpmResult_powers)
        .def_readonly("first_order", &ExpmResult::first_order, docs::ExpmResult_first_order)
        .def_readonly("remainder", &ExpmResult::remainder, docs::ExpmResult_remainder);


    // ExpmMixedResult -----------------------------------------------------------------------------

    py::class_<ExpmMixedResult>(m, "ExpmMixedResult", docs::ExpmMixedResult)
        .def_readonly("enclosure", &ExpmMixedResult::enclosure, docs::ExpmMixedResult_enclosure)
        .def_readonly("enclosure_rest", &ExpmMixedResult::enclosure_rest,
                      docs::ExpmMixedResult_enclosure_rest)
        .def_readonly("powers", &ExpmMixedResult::powers, docs::ExpmMixedResult_powers)
        .def_readonly("powers2", &ExpmMixedResult::powers2, docs::ExpmMixedResult_powers2)
        .def_readonly("remainder", &ExpmMixedResult::remainder, docs::ExpmMixedResult_remainder);
}

/// An optional initial order and power, given together or not at all.
bool initial_given(const std::optional<int64_t> &order, const std::optional<Interval> &power) {
    if (order.has_value() != power.has_value()) {
        CORA_FAIL(Error::wrong_value, "give initial_order and initial_power together");
    }
    return order.has_value();
}

/// The Python function `powers`.
auto aux_powers(const Interval &A, int64_t max_order, Opt initial_order,
                const OptI &initial_power) {
    const cora::detail::NamedCall call("mat_exp.powers"); // the messages name the Python call
    if (initial_given(initial_order, initial_power)) {
        return mat_exp::powers(A, max_order, *initial_order, *initial_power);
    }
    return mat_exp::powers(A, max_order);
}

/// The Python function `expm`.
auto aux_expm(const Interval &A, int64_t max_order, std::optional<double> r, Opt initial_order,
              const OptI &initial_power) {
    const cora::detail::NamedCall call("mat_exp.expm"); // the messages name the Python call
    if (initial_given(initial_order, initial_power)) {
        return mat_exp::expm(A, r.value_or(1.0), max_order, *initial_order, *initial_power);
    }
    return r ? mat_exp::expm(A, *r, max_order) : mat_exp::expm(A, max_order);
}

/// The Python function `expm_independent`.
auto aux_expm_independent(const Interval &A, int64_t max_order, Opt initial_order,
                          const OptI &initial_power) {
    const cora::detail::NamedCall call("mat_exp.expm_independent"); // the Python call
    if (initial_given(initial_order, initial_power)) {
        return mat_exp::expm_independent(A, max_order, *initial_order, *initial_power);
    }
    return mat_exp::expm_independent(A, max_order);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The matrix exponential of an interval matrix: the submodule cora.dynamics.mat_exp.
void bind_mat_exp(py::module_ &parent) {
    py::module_ m = parent.def_submodule(
        "mat_exp", "The matrix exponential of an interval matrix (an Interval of matrix bounds)");
    bind_expm_results(m);
    using IntervalPair = std::pair<Interval, Interval> (*)(const Interval &, double);


    // Series and exponentials ---------------------------------------------------------------------

    m.def("dependent_terms", static_cast<IntervalPair>(&mat_exp::dependent_terms), py::arg("A"),
          py::arg("r"), docs::dependent_terms_Interval_double);
    m.def("exponential_remainder", &mat_exp::exponential_remainder, py::arg("A"),
          py::arg("max_order"), docs::exponential_remainder);
    m.def("powers", &aux_powers, py::arg("A"), py::arg("max_order"),
          py::arg("initial_order") = py::none(), py::arg("initial_power") = py::none(),
          docs::powers_Interval_int64t_int64t_Interval);
    m.def("expm", &aux_expm, py::arg("A"), py::arg("max_order") = 10, py::arg("r") = py::none(),
          py::arg("initial_order") = py::none(), py::arg("initial_power") = py::none(),
          docs::expm_Interval_double_int64t_int64t_Interval);
    m.def("expm_independent", &aux_expm_independent, py::arg("A"), py::arg("max_order"),
          py::arg("initial_order") = py::none(), py::arg("initial_power") = py::none(),
          docs::expm_independent_Interval_int64t_int64t_Interval);
    using Mixed = mat_exp::ExpmMixedResult (*)(const Interval &, double, int64_t, int64_t);
    m.def("expm_mixed", static_cast<Mixed>(&mat_exp::expm_mixed), py::arg("A"), py::arg("r"),
          py::arg("intermediate_order"), py::arg("max_order"),
          docs::expm_mixed_Interval_double_int64t_int64t);
    using IndMixed = mat_exp::ExpmMixedResult (*)(const Interval &, int64_t, int64_t);
    m.def("expm_independent_mixed", static_cast<IndMixed>(&mat_exp::expm_independent_mixed),
          py::arg("A"), py::arg("intermediate_order"), py::arg("max_order"),
          docs::expm_independent_mixed_Interval_int64t_int64t);
    m.def("expm_taylor_horner_scaling", &mat_exp::expm_taylor_horner_scaling, py::arg("A"),
          py::arg("max_order"), py::arg("style"), py::arg("scaling_exponent") = 1,
          docs::expm_taylor_horner_scaling);
    m.def("expm_different_algorithms", &mat_exp::expm_different_algorithms, py::arg("A"),
          py::arg("max_order"), py::arg("style"), py::arg("scaling_exponent") = 1,
          docs::expm_different_algorithms);
    m.def(
        "expm_norm_infinity",
        [](const Interval &A, double t) { return values(mat_exp::expm_norm_infinity(A, t)); },
        py::arg("A"), py::arg("t"), docs::expm_norm_infinity);
    m.def(
        "expm_absolute_bound",
        [](const Interval &A, double t) { return matrix(mat_exp::expm_absolute_bound(A, t)); },
        py::arg("A"), py::arg("t"), docs::expm_absolute_bound);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
