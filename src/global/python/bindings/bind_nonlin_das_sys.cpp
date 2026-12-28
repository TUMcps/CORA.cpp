// bind_nonlin_das_sys - the Python binding of nonlin das sys
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/runge_kutta4.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_reach.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/dynamics/power_system/power_system.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::dynamics;
using cora::sets::Zonotope;
using namespace cora::tensor;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A NonlinDASys from Python arguments.
auto aux_from_functions(const py::function &f, const py::function &g, int64_t dim, int64_t inputs,
                        int64_t constraints, const std::optional<py::function> &h,
                        int64_t outputs) {
    // f and g run once, here, on symbolic states, algebraic variables and inputs
    const auto rows = [](const py::function &fn) {
        return [fn](const std::vector<Expr> &x, const std::vector<Expr> &y,
                    const std::vector<Expr> &u) { return fn(x, y, u).cast<std::vector<Expr>>(); };
    };
    return h ? NonlinDASys(rows(f), rows(g), dim, inputs, constraints, rows(*h), outputs)
             : NonlinDASys(rows(f), rows(g), dim, inputs, constraints);
}

/// NonlinDASys `output_set` for Python.
auto aux_nonlin_da_sys_output_set(const NonlinDASys &sys, const ReachSet<> &R,
                                  const std::optional<Zonotope> &input_set, const py::object &input,
                                  int tensor_order_output) {
    return sys.output_set(R, {.input_set = input_set, .input = optional_array(input, "input")},
                          alg::DiscreteLinearization{.tensor_order_output = tensor_order_output});
}

/// NonlinDASys `consistent_initial_state` for Python.
auto aux_nonlin_da_sys_consistent_initial_state(const NonlinDASys &sys, const py::object &x0,
                                                const py::object &y0, const py::object &u0) {
    return values(
        sys.consistent_initial_state(point_of(x0, "x0"), point_of(y0, "y0"), point_of(u0, "u0")));
}

/// NonlinDASys `steady_state` for Python.
auto aux_nonlin_da_sys_steady_state(const NonlinDASys &sys, const py::object &x0,
                                    const py::object &y0, const py::object &u0) {
    // the state and y as a pair of vectors
    const auto [x, y] =
        sys.steady_state(point_of(x0, "x0"), point_of(y0, "y0"), point_of(u0, "u0"));
    return py::make_tuple(values(x), values(y));
}

/// NonlinDASys `reach` for Python.
auto aux_nonlin_da_sys_reach(const py::object &self, const py::args &args,
                             const py::kwargs &kwargs) {
    // the problem and the algorithm from the keywords
    const NonlinDASys &sys = py::cast<const NonlinDASys &>(self);
    return run_with_kwargs<ReachProblem<>, alg::DaeReach>(
        self, "reach", args, kwargs, {},
        [&](const ReachProblem<> &p, const alg::DaeReach &a) { return py::cast(sys.reach(p, a)); });
}

/// NonlinDASys `simulate` for Python.
auto aux_nonlin_da_sys_simulate(const NonlinDASys &sys, const py::object &x0,
                                const py::object &y_guess, double t_final, double time_step,
                                const py::object &u, double max_step) {
    // the Runge-Kutta samples of x and y
    return sys.simulate(point_of(x0, "x0"), point_of(y_guess, "y_guess"), point_of(u, "u"), t_final,
                        alg::RungeKutta4{.time_step = time_step, .max_step = max_step});
}

/// The inputs of the points x: none are m = 0 values per point.
Tensor aux_inputs(const py::object &u, const Tensor &x) {
    if (!u.is_none()) {
        return point_of(u, "the input");
    }
    Shape shape = x.shape();
    shape.back() = 0;
    return x.zeros_like(shape);
}

/// NonlinDASys `dynamics` for Python: f(x, y, u), with the arguments of ContDynamics first.
auto aux_nonlin_da_sys_dynamics(const NonlinDASys &sys, const py::object &x, const py::object &u,
                                const py::object &y) {
    if (y.is_none()) {
        CORA_FAIL(Error::wrong_value, "f(x, y, u) needs the algebraic variables y");
    }
    const Tensor states = point_of(x, "the states");
    return values(
        sys.dynamics(states, point_of(y, "the algebraic variables"), aux_inputs(u, states)));
}

/// NonlinDASys `constraints` for Python: g(x, y, u).
auto aux_nonlin_da_sys_constraints(const NonlinDASys &sys, const py::object &x, const py::object &y,
                                   const py::object &u) {
    const Tensor states = point_of(x, "the states");
    return values(
        sys.constraints(states, point_of(y, "the algebraic variables"), aux_inputs(u, states)));
}

/// The class PowerSystemCase with its fields, G and B as matrices.
void aux_bind_power_system_case(py::module_ &m) {
    py::class_<GeneratorParameters>(m, "GeneratorParameters", docs::GeneratorParameters)
        .def(py::init<>())
        .def_readwrite("omega_s", &GeneratorParameters::omega_s, docs::GeneratorParameters_omega_s)
        .def_readwrite("D", &GeneratorParameters::D, docs::GeneratorParameters_D)
        .def_readwrite("M", &GeneratorParameters::M, docs::GeneratorParameters_M)
        .def_readwrite("R_d", &GeneratorParameters::R_d, docs::GeneratorParameters_R_d)
        .def_readwrite("T_sv", &GeneratorParameters::T_sv, docs::GeneratorParameters_T_sv)
        .def_readwrite("Y_m", &GeneratorParameters::Y_m, docs::GeneratorParameters_Y_m)
        .def_readwrite("Psi_g", &GeneratorParameters::Psi_g, docs::GeneratorParameters_Psi_g);
    py::class_<PowerSystemCase>(m, "PowerSystemCase", docs::PowerSystemCase)
        .def(py::init<>())
        .def_readwrite("name", &PowerSystemCase::name, docs::PowerSystemCase_name)
        .def_readwrite("generator", &PowerSystemCase::generator, docs::PowerSystemCase_generator)
        .def_readwrite("load", &PowerSystemCase::load, docs::PowerSystemCase_load)
        .def_readwrite("input", &PowerSystemCase::input, docs::PowerSystemCase_input)
        .def_readwrite("slack", &PowerSystemCase::slack, docs::PowerSystemCase_slack)
        .def_readwrite("fault", &PowerSystemCase::fault, docs::PowerSystemCase_fault)
        .def_property(
            "G", [](const PowerSystemCase &c) { return values(c.G); },
            [](PowerSystemCase &c, const py::object &G) { c.G = matrix_of(G, "G"); },
            docs::PowerSystemCase_G)
        .def_property(
            "B", [](const PowerSystemCase &c) { return values(c.B); },
            [](PowerSystemCase &c, const py::object &B) { c.B = matrix_of(B, "B"); },
            docs::PowerSystemCase_B)
        .def_readwrite("Pd", &PowerSystemCase::Pd, docs::PowerSystemCase_Pd)
        .def_readwrite("Qd", &PowerSystemCase::Qd, docs::PowerSystemCase_Qd)
        .def_readwrite("VM", &PowerSystemCase::VM, docs::PowerSystemCase_VM)
        .def_readwrite("parameters", &PowerSystemCase::parameters,
                       docs::PowerSystemCase_parameters);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The differential-algebraic systems: f(x, y, u) and g(x, y, u) as symbolic expressions.
void bind_nonlin_das_sys(py::module_ &m) {
    // NonlinDASys ---------------------------------------------------------------------------------

    py::class_<NonlinDASys, ContDynamics>(m, "NonlinDASys", docs::NonlinDASys)
        .def(py::init(&aux_from_functions), py::arg("f"), py::arg("g"), py::arg("dim"),
             py::arg("inputs") = 0, py::arg("constraints") = 1, py::arg("h") = py::none(),
             py::arg("outputs") = 0,
             docs::NonlinDASys_NonlinDASys_DaeDynamics_DaeDynamics_int64t_int64t_int64t)
        .def_property_readonly("has_output_equation", &NonlinDASys::has_output_equation,
                               docs::NonlinDASys_has_output_equation)
        .def_property_readonly("constraint_dim", &NonlinDASys::constraint_dim,
                               docs::NonlinDASys_constraint_dim)
        .def("dynamics", &aux_nonlin_da_sys_dynamics, py::arg("x"), py::arg("u") = py::none(),
             py::arg("y") = py::none(), docs::NonlinDASys_dynamics)
        .def("constraints", &aux_nonlin_da_sys_constraints, py::arg("x"), py::arg("y"),
             py::arg("u") = py::none(), docs::NonlinDASys_constraints)
        .def("consistent_initial_state", &aux_nonlin_da_sys_consistent_initial_state, py::arg("x0"),
             py::arg("y0"), py::arg("u0") = py::list(), docs::NonlinDASys_consistent_initial_state)
        .def("steady_state", &aux_nonlin_da_sys_steady_state, py::arg("x0"), py::arg("y0"),
             py::arg("u0") = py::list(), docs::NonlinDASys_steady_state)
        .def("output_set", &aux_nonlin_da_sys_output_set, py::arg("R"),
             py::arg("input_set") = py::none(), py::arg("input") = py::none(),
             py::arg("tensor_order_output") = 2, docs::NonlinDASys_output_set)
        .def("reach", &aux_nonlin_da_sys_reach,
             docs::NonlinDASys_reach_ReachProblem_DaeReachOf_DaeDecomposition)
        .def("simulate", &aux_nonlin_da_sys_simulate, py::arg("x0"), py::arg("y_guess"),
             py::arg("t_final"), py::arg("time_step"), py::arg("u") = py::list(),
             py::arg("max_step") = 1e-3,
             docs::NonlinDASys_simulate_Tensor_Tensor_Tensor_double_NonlinearSimulate);


    // Power Systems -------------------------------------------------------------------------------

    aux_bind_power_system_case(m);
    m.def("load_power_system_case", &load_power_system_case, py::arg("file"), py::arg("name") = "",
          docs::load_power_system_case);
    m.def("power_system2cora", &power_system2cora, py::arg("grid"), docs::power_system2cora);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
