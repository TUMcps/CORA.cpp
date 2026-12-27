// bind_lin_param_sys - the Python binding of lin param sys
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_reach.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bindings.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A LinParamSys from Python arguments.
auto aux_from_matrix_zonotope(const Zonotope &A, const py::object &B, const py::object &c,
                              const std::string &type) {
    const auto opt = [](const py::object &o, const char *what, bool is_matrix) {
        if (o.is_none()) {
            return std::optional<Tensor>();
        }
        return std::optional<Tensor>(is_matrix ? matrix_of(o, what) : point_of(o, what));
    };
    // constant or varying parameters, as CORA's 'constParam' and 'varParam'
    if (type != "constant" && type != "varying") {
        CORA_FAIL(Error::wrong_value, "type is 'constant' or 'varying', got '" + type + "'");
    }
    return LinParamSys(A, opt(B, "B", true), opt(c, "c", false),
                       type == "constant" ? ParamType::constant : ParamType::varying);
}

/// LinParamSys `type` for Python.
auto aux_type(const LinParamSys &sys) {
    return std::string(sys.type() == ParamType::constant ? "constant" : "varying");
}

/// The options of LinParamStandard from the keywords.
auto aux_options(const py::kwargs &kwargs) {
    py::dict rest;
    for (const auto &item : kwargs) {
        rest[item.first] = item.second;
    }
    const auto alg = fill_checked(alg::LinParamStandard{}, rest);
    refuse_leftovers(rest, field_names<alg::LinParamStandard>());
    return alg;
}

/// LinParamSys `reach` for Python.
auto aux_reach(const py::object &self, const py::args &args, const py::kwargs &kwargs) {
    const LinParamSys &sys = py::cast<const LinParamSys &>(self);
    return run_with_kwargs<ReachProblem<>, alg::LinParamReach>(
        self, "reach", args, kwargs, {}, [&](const ReachProblem<> &p, const alg::LinParamReach &a) {
            // reach with the problem and the algorithm as keywords
            return py::cast(sys.reach(p, a));
        });
}

/// LinParamSys `init_reach_input_dependence` for Python.
auto aux_init_reach_input_dependence(const LinParamSys &sys, const Zonotope &R_init,
                                     const Zonotope &U, const Zonotope &u_const,
                                     const py::kwargs &kwargs) {
    return sys.init_reach_input_dependence(R_init, U, u_const, aux_options(kwargs));
}

/// LinParamSys `error_solution` for Python.
auto aux_error_solution(const LinParamSys &sys, const Zonotope &V, const py::kwargs &kwargs) {
    return sys.error_solution(V, aux_options(kwargs));
}

/// LinParamSys `at` for Python.
auto aux_at(const LinParamSys &sys, const py::object &p) { return sys.at(point_of(p, "p")); }

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_lin_param_sys(py::module_ &m) {
    py::class_<LinParamSys, ContDynamics> cls(m, "LinParamSys", docs::LinParamSys);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init(&aux_from_matrix_zonotope), py::arg("A"), py::arg("B") = py::none(),
            py::arg("c") = py::none(), py::arg("type") = "constant", docs::LinParamSys_LinParamSys);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly("A", &LinParamSys::A, docs::LinParamSys_A)
        .def_property_readonly("type", &aux_type, docs::LinParamSys_type);


    // Operations ----------------------------------------------------------------------------------

    cls.def("at", &aux_at, py::arg("p"), docs::LinParamSys_at);


    // Simulation ----------------------------------------------------------------------------------

    cls.def("simulate", &simulate_parametric<LinParamSys>, docs::Dynamics_simulate)
        .def("simulate_random", &simulate_random_parametric<LinParamSys>,
             docs::LinParamSys_simulate_random_ReachProblemSet_int64t_Rng);


    // Reachability --------------------------------------------------------------------------------

    cls.def("error_solution", &aux_error_solution, py::arg("V"), docs::LinParamSys_error_solution)
        .def("init_reach_input_dependence", &aux_init_reach_input_dependence, py::arg("R_init"),
             py::arg("U"), py::arg("u_const"), docs::LinParamSys_init_reach_input_dependence)
        .def("reach", &aux_reach, docs::LinParamSys_reach_ReachProblem_ReachOfLinParamSys);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
