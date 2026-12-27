// bind_mat_zonotope - the Python binding of the exponentials of matrix zonotopes and polytopes
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <utility>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The Python function `powers`.
auto aux_powers(const Zonotope &A, int64_t max_order, std::optional<int64_t> initial_order,
                const std::optional<Zonotope> &initial_power) {
    if (initial_order.has_value() != initial_power.has_value()) {
        CORA_FAIL(Error::wrong_value, "give initial_order and initial_power together");
    }
    if (initial_order) {
        return mat_exp::powers(A, max_order, *initial_order, *initial_power);
    }
    return mat_exp::powers(A, max_order);
}

/// The Python function `expm_one_param`.
auto aux_expm_one_param(const Zonotope &A, double r, int64_t max_order, const py::object &u_trans) {
    if (u_trans.is_none()) {
        return mat_exp::expm_one_param(A, r, max_order);
    }
    if (py::isinstance<Zonotope>(u_trans)) {
        return mat_exp::expm_one_param(A, r, max_order, py::cast<Zonotope>(u_trans));
    }
    const Tensor u = point_of(u_trans, "u_trans"); // the zonotope (u, 0)
    return mat_exp::expm_one_param(A, r, max_order,
                                   Zonotope(u, u.zeros_like({0, u.shape().back()})));
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The matrix exponential of a matrix zonotope (Zonotope.matrix): overloads in
/// cora.dynamics.mat_exp.
void bind_mat_zonotope(py::module_ &parent) {
    py::module_ m = parent.attr("mat_exp").cast<py::module_>();
    using mat_exp::ExpmOneParamResult;
    using mat_exp::ZonotopeExpmMixedResult;


    // ZonotopeExpmMixedResult ---------------------------------------------------------------------

    py::class_<ZonotopeExpmMixedResult>(m, "ZonotopeExpmMixedResult", docs::ZonotopeExpmMixedResult)
        .def_readonly("enclosure", &ZonotopeExpmMixedResult::enclosure,
                      docs::ZonotopeExpmMixedResult_enclosure)
        .def_readonly("enclosure_rest", &ZonotopeExpmMixedResult::enclosure_rest,
                      docs::ZonotopeExpmMixedResult_enclosure_rest)
        .def_readonly("powers", &ZonotopeExpmMixedResult::powers,
                      docs::ZonotopeExpmMixedResult_powers)
        .def_readonly("powers2", &ZonotopeExpmMixedResult::powers2,
                      docs::ZonotopeExpmMixedResult_powers2)
        .def_readonly("remainder", &ZonotopeExpmMixedResult::remainder,
                      docs::ZonotopeExpmMixedResult_remainder);


    // ExpmOneParamResult --------------------------------------------------------------------------

    py::class_<ExpmOneParamResult>(m, "ExpmOneParamResult", docs::ExpmOneParamResult)
        .def_readonly("enclosure", &ExpmOneParamResult::enclosure,
                      docs::ExpmOneParamResult_enclosure)
        .def_readonly("remainder", &ExpmOneParamResult::remainder,
                      docs::ExpmOneParamResult_remainder)
        .def_readonly("powers", &ExpmOneParamResult::powers, docs::ExpmOneParamResult_powers)
        .def_readonly("constant_input", &ExpmOneParamResult::constant_input,
                      docs::ExpmOneParamResult_constant_input);
    using ZonotopePair = std::pair<Zonotope, Zonotope> (*)(const Zonotope &, double);


    // Series and exponentials ---------------------------------------------------------------------

    m.def("dependent_terms", static_cast<ZonotopePair>(&mat_exp::dependent_terms), py::arg("A"),
          py::arg("r"), docs::dependent_terms_Zonotope_double);
    m.def("matrix_power", py::overload_cast<const Zonotope &, int64_t>(&mat_exp::matrix_power),
          py::arg("A"), py::arg("exponent"), docs::matrix_power_Zonotope_int64t);
    m.def("powers", &aux_powers, py::arg("A"), py::arg("max_order"),
          py::arg("initial_order") = py::none(), py::arg("initial_power") = py::none(),
          docs::powers_Zonotope_int64t_int64t_Zonotope);
    m.def("expm", py::overload_cast<const Zonotope &, int64_t>(&mat_exp::expm), py::arg("A"),
          py::arg("max_order") = 10, docs::expm_Zonotope_int64t);
    m.def("expm_independent",
          py::overload_cast<const Zonotope &, int64_t>(&mat_exp::expm_independent), py::arg("A"),
          py::arg("max_order"), docs::expm_independent_Zonotope_int64t);
    using Mixed = ZonotopeExpmMixedResult (*)(const Zonotope &, double, int64_t, int64_t);
    m.def("expm_mixed", static_cast<Mixed>(&mat_exp::expm_mixed), py::arg("A"), py::arg("r"),
          py::arg("intermediate_order"), py::arg("max_order"),
          docs::expm_mixed_Zonotope_double_int64t_int64t);
    using IndMixed = ZonotopeExpmMixedResult (*)(const Zonotope &, int64_t, int64_t);
    m.def("expm_independent_mixed", static_cast<IndMixed>(&mat_exp::expm_independent_mixed),
          py::arg("A"), py::arg("intermediate_order"), py::arg("max_order"),
          docs::expm_independent_mixed_Zonotope_int64t_int64t);
    m.def("expm_one_param", &aux_expm_one_param, py::arg("A"), py::arg("r"), py::arg("max_order"),
          py::arg("u_trans") = py::none(), docs::expm_one_param);


    // Matrix polytopes ----------------------------------------------------------------------------

    using mat_exp::PolytopeExpmMixedResult;
    py::class_<PolytopeExpmMixedResult>(m, "PolytopeExpmMixedResult", docs::PolytopeExpmMixedResult)
        .def_readonly("enclosure", &PolytopeExpmMixedResult::enclosure,
                      docs::PolytopeExpmMixedResult_enclosure)
        .def_readonly("remainder", &PolytopeExpmMixedResult::remainder,
                      docs::PolytopeExpmMixedResult_remainder);
    m.def("matrix_power", py::overload_cast<const Polytope &, int64_t>(&mat_exp::matrix_power),
          py::arg("A"), py::arg("exponent"), docs::matrix_power_Polytope_int64t);
    m.def("expm", py::overload_cast<const Polytope &, int64_t>(&mat_exp::expm), py::arg("A"),
          py::arg("max_order") = 10, docs::expm_Polytope_int64t);
    m.def("expm_independent",
          py::overload_cast<const Polytope &, int64_t>(&mat_exp::expm_independent), py::arg("A"),
          py::arg("max_order"), docs::expm_independent_Polytope_int64t);
    using PolytopeMixed = PolytopeExpmMixedResult (*)(const Polytope &, int64_t, int64_t);
    m.def("expm_independent_mixed", static_cast<PolytopeMixed>(&mat_exp::expm_independent_mixed),
          py::arg("A"), py::arg("intermediate_order"), py::arg("max_order"),
          docs::expm_independent_mixed_Polytope_int64t_int64t);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
