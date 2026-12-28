// bind_nonlin_param_sys - the Python binding of nonlinear systems with uncertain parameters
//
// The dynamics are Python functions f(x, u, p) and g(x, u, p) of symbolic values, which are called
// once when the system is made.
//
// Syntax:
//           sys = cora.dynamics.NonlinParamSys(f, dim=2, params=1)
//
// See also: cora/dynamics/nonlin_param_sys/nonlin_param_sys.h, bindings.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python binding.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/nonlin_param_sys/algorithms/param_linearization.h"
#include "cora/dynamics/nonlin_param_sys/algorithms/parameter_fit.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization_adaptive.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;
using tensor::Expr;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The algorithms of reach.
using NonlinParamReach =
    std::variant<alg::Linearization, alg::LinearizationAdaptive, alg::ParamLinearization>;

/// A NonlinParamSys from Python arguments.
auto aux_from_functions(const py::function &f, int64_t dim, int64_t params, int64_t inputs,
                        const std::optional<py::function> &g, int64_t outputs,
                        const std::string &type) {
    const auto rows = [](const py::function &fn) {
        return [fn](const std::vector<Expr> &x, const std::vector<Expr> &u,
                    const std::vector<Expr> &p) { return fn(x, u, p).cast<std::vector<Expr>>(); };
    };
    if (type != "constant" && type != "varying") {
        CORA_FAIL(Error::wrong_value, "type is 'constant' or 'varying', got '" + type + "'");
    }
    const ParamType kind = type == "constant" ? ParamType::constant : ParamType::varying;
    return g ? NonlinParamSys(rows(f), dim, inputs, params, rows(*g), outputs, kind)
             : NonlinParamSys(rows(f), dim, inputs, params, kind);
}

/// NonlinParamSys `type` for Python.
auto aux_type(const NonlinParamSys &sys) {
    return std::string(sys.type() == ParamType::constant ? "constant" : "varying");
}

/// NonlinParamSys `at` for Python.
auto aux_at(const NonlinParamSys &sys, const py::object &p) { return sys.at(point_of(p, "p")); }

/// NonlinParamSys `reach` for Python.
auto aux_reach(const py::object &self, const py::args &args, const py::kwargs &kwargs) {
    const NonlinParamSys &sys = py::cast<const NonlinParamSys &>(self);
    return run_with_kwargs<ReachProblem<>, NonlinParamReach>(
        self, "reach", args, kwargs, {}, [&](const ReachProblem<> &p, const NonlinParamReach &a) {
            return std::visit([&](const auto &alg) { return py::cast(sys.reach(p, alg)); }, a);
        });
}

/// The options Alg of a call from its keywords.
template <class Alg>
Alg aux_options(const py::kwargs &kwargs) {
    py::dict rest;
    for (const auto &item : kwargs) {
        rest[item.first] = item.second;
    }
    const Alg alg = fill_checked(Alg{}, rest);
    refuse_leftovers(rest, field_names<Alg>());
    return alg;
}

/// NonlinParamSys `init_reach` for Python.
auto aux_init_reach(const NonlinParamSys &sys, const Zonotope &R0, const Interval &P,
                    const std::optional<Zonotope> &U, const py::kwargs &kwargs) {
    return sys.init_reach(R0, U, P, aux_options<alg::ParamLinearization>(kwargs));
}

/// NonlinParamSys `post` for Python.
auto aux_post(const NonlinParamSys &sys, const ParamStep &step, const Interval &P,
              const std::optional<Zonotope> &U, const py::kwargs &kwargs) {
    return sys.post(step, U, P, aux_options<alg::ParamLinearization>(kwargs));
}

/// NonlinParamSys `linearize` for Python.
auto aux_linearize(const NonlinParamSys &sys, const Zonotope &R, const Interval &P,
                   double time_step, const std::optional<Zonotope> &U) {
    return sys.linearize(R, U, P, time_step);
}

/// NonlinParamSys `output_set` for Python.
auto aux_output_set(const NonlinParamSys &sys, const ReachSet<> &R, const Interval &parameter_set,
                    const std::optional<Zonotope> &input_set, int tensor_order_output) {
    return sys.output_set(R, {.input_set = input_set, .parameter_set = parameter_set},
                          alg::DiscreteLinearization{.tensor_order_output = tensor_order_output});
}

/// NonlinParamSys `estimate_parameter` for Python.
auto aux_estimate_parameter(const NonlinParamSys &sys, const Trajectory &trajectories,
                            const py::kwargs &kwargs) {
    return values(sys.estimate_parameter(trajectories, aux_options<alg::ParameterFit>(kwargs)));
}

/// The structs of the steps and of the linearization.
void aux_bind_steps(py::module_ &m) {
    py::class_<ParamStep>(m, "ParamStep", docs::ParamStep)
        .def_readonly("time_interval", &ParamStep::time_interval, docs::ParamStep_time_interval)
        .def_readonly("time_point", &ParamStep::time_point, docs::ParamStep_time_point)
        .def_property_readonly(
            "error", [](const ParamStep &s) { return values(s.error); }, docs::ParamStep_error);
    py::class_<ParamLinearized>(m, "ParamLinearized", docs::ParamLinearized)
        .def_property_readonly(
            "x_star", [](const ParamLinearized &l) { return values(l.x_star); },
            docs::ParamLinearized_x_star)
        .def_property_readonly(
            "u_star", [](const ParamLinearized &l) { return values(l.u_star); },
            docs::ParamLinearized_u_star)
        .def_readonly("f0", &ParamLinearized::f0, docs::ParamLinearized_f0)
        .def_readonly("A", &ParamLinearized::A, docs::ParamLinearized_A)
        .def_readonly("B", &ParamLinearized::B, docs::ParamLinearized_B);
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_nonlin_param_sys(py::module_ &m) {
    aux_bind_steps(m);
    py::class_<NonlinParamSys, ContDynamics> cls(m, "NonlinParamSys", docs::NonlinParamSys);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init(&aux_from_functions), py::arg("f"), py::arg("dim"), py::arg("params"),
            py::arg("inputs") = 0, py::arg("g") = py::none(), py::arg("outputs") = 0,
            py::arg("type") = "constant",
            docs::NonlinParamSys_NonlinParamSys_ParamVectorField_int64t_int64t_int64t_ParamType);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly("param_dim", &NonlinParamSys::param_dim,
                              docs::NonlinParamSys_param_dim)
        .def_property_readonly("type", &aux_type, docs::NonlinParamSys_type)
        .def_property_readonly("has_output_equation", &NonlinParamSys::has_output_equation,
                               docs::NonlinParamSys_has_output_equation)
        .def_property_readonly("joint", &NonlinParamSys::joint, docs::NonlinParamSys_joint);


    // Operations ----------------------------------------------------------------------------------

    cls.def("at", &aux_at, py::arg("p"), docs::NonlinParamSys_at)
        .def("estimate_parameter", &aux_estimate_parameter, py::arg("trajectories"),
             docs::NonlinParamSys_estimate_parameter)
        .def("nonlinear_sys", &NonlinParamSys::nonlinear_sys, docs::NonlinParamSys_nonlinear_sys);


    // Simulation ----------------------------------------------------------------------------------

    cls.def("simulate", &simulate_parametric<NonlinParamSys>, docs::Dynamics_simulate)
        .def("simulate_random", &simulate_random_parametric<NonlinParamSys>,
             docs::NonlinParamSys_simulate_random_ReachProblemSet_int64t_Rng);


    // Reachability --------------------------------------------------------------------------------

    cls.def("init_reach", &aux_init_reach, py::arg("R0"), py::arg("P"), py::arg("U") = py::none(),
            docs::NonlinParamSys_init_reach)
        .def("linearize", &aux_linearize, py::arg("R"), py::arg("P"), py::arg("time_step"),
             py::arg("U") = py::none(), docs::NonlinParamSys_linearize)
        .def("output_set", &aux_output_set, py::arg("R"), py::arg("parameter_set"),
             py::arg("input_set") = py::none(), py::arg("tensor_order_output") = 2,
             docs::NonlinParamSys_output_set)
        .def("post", &aux_post, py::arg("step"), py::arg("P"), py::arg("U") = py::none(),
             docs::NonlinParamSys_post)
        .def("reach", &aux_reach, docs::NonlinParamSys_reach_ReachProblem_ReachOfNonlinParamSys);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
