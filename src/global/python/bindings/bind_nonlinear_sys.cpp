// bind_nonlinear_sys - the Python binding of nonlinear sys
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

/// The dynamics as symbolic expressions: `x` is a list of Expr, `f(x)` a list of Expr or numbers.
void bind_nonlinear_sys(py::module_ &m) {
    // the results of the steps
    py::class_<Linearized>(m, "Linearized", "The affine system of a step (CORA's linearize).")
        .def_property_readonly(
            "x_star", [](const Linearized &l) { return values(l.x_star); },
            "The expansion point of the state")
        .def_property_readonly(
            "u_star", [](const Linearized &l) { return values(l.u_star); },
            "The expansion point of the input")
        .def_property_readonly(
            "f0", [](const Linearized &l) { return values(l.f0); }, "f at the expansion point")
        // the affine system and its input
        .def_readonly("sys", &Linearized::sys, "x' = A x + u")
        .def_readonly("U", &Linearized::U, "The centered input set in the state space")
        .def_property_readonly(
            "u_const", [](const Linearized &l) { return values(l.u_const); }, "The constant input");
    // one step of reach
    py::class_<NonlinearStep>(m, "NonlinearStep", "One step of init_reach or post.")
        .def_readonly("time_interval", &NonlinearStep::time_interval, "The set over the step")
        .def_readonly("time_point", &NonlinearStep::time_point, "The set at the end")
        .def_property_readonly(
            "error", [](const NonlinearStep &s) { return values(s.error.squeeze(-1)); },
            "The linearization error of the step");
    py::class_<Expr>(m, "Expr",
                     "A symbolic expression of the states, differentiated by the system.")
        .def(py::init<double>(), py::arg("value"))
        // the variables, the arithmetic and the derivative
        .def_static("var", &Expr::var, py::arg("i"), "The i-th state")
        .def("__add__", [](const Expr &a, const Expr &b) { return a + b; })
        .def("__radd__", [](const Expr &a, const Expr &b) { return b + a; })
        .def("__sub__", [](const Expr &a, const Expr &b) { return a - b; })
        .def("__rsub__", [](const Expr &a, const Expr &b) { return b - a; })
        .def("__mul__", [](const Expr &a, const Expr &b) { return a * b; })
        .def("__rmul__", [](const Expr &a, const Expr &b) { return b * a; })
        .def("__truediv__", [](const Expr &a, const Expr &b) { return a / b; })
        .def("__rtruediv__", [](const Expr &a, const Expr &b) { return b / a; })
        .def("__neg__", [](const Expr &a) { return -a; })
        .def(
            "__pow__", [](const Expr &a, int n) { return pow(a, n); }, py::arg("n"))
        .def(
            "__pow__", [](const Expr &a, double p) { return pow(a, p); }, py::arg("p"))
        .def("diff", &Expr::diff, py::arg("i"), "The derivative with respect to the i-th state")
        .def("eval", py::overload_cast<const std::vector<double> &>(&Expr::eval, py::const_),
             py::arg("x"), "The value at the point x (a list of numbers)");
    py::implicitly_convertible<double, Expr>();
    // numbers convert to expressions
    py::implicitly_convertible<int, Expr>();
    // the functions of expressions
    m.def(
        "sin", [](const Expr &a) { return sin(a); }, py::arg("e"),
        "The sine of a symbolic expression");
    m.def(
        "cos", [](const Expr &a) { return cos(a); }, py::arg("e"),
        "The cosine of a symbolic expression");
    m.def(
        "exp", [](const Expr &a) { return exp(a); }, py::arg("e"),
        "The exponential of a symbolic expression");
    // tan and log
    m.def(
        "tan", [](const Expr &a) { return tan(a); }, py::arg("e"),
        "The tangent of a symbolic expression");
    m.def(
        "log", [](const Expr &a) { return log(a); }, py::arg("e"),
        "The natural logarithm of a symbolic expression");
    // the inverse functions and the hyperbolic ones
    m.def(
        "asin", [](const Expr &a) { return asin(a); }, py::arg("e"),
        "The arcsine of a symbolic expression");
    // the rest, one by one
    m.def(
        "acos", [](const Expr &a) { return acos(a); }, py::arg("e"),
        "The arccosine of a symbolic expression");
    m.def(
        "atan", [](const Expr &a) { return atan(a); }, py::arg("e"),
        "The arctangent of a symbolic expression");
    // the hyperbolic functions
    m.def(
        "sinh", [](const Expr &a) { return sinh(a); }, py::arg("e"),
        "The hyperbolic sine of a symbolic expression");
    m.def(
        "cosh", [](const Expr &a) { return cosh(a); }, py::arg("e"),
        "The hyperbolic cosine of a symbolic expression");
    m.def(
        "tanh", [](const Expr &a) { return tanh(a); }, py::arg("e"),
        "The hyperbolic tangent of a symbolic expression");
    // the inverse hyperbolic functions
    m.def(
        "asinh", [](const Expr &a) { return asinh(a); }, py::arg("e"),
        "The inverse hyperbolic sine of a symbolic expression");
    m.def(
        "acosh", [](const Expr &a) { return acosh(a); }, py::arg("e"),
        "The inverse hyperbolic cosine of a symbolic expression");
    m.def(
        "atanh", [](const Expr &a) { return atanh(a); }, py::arg("e"),
        "The inverse hyperbolic tangent of a symbolic expression");
    m.def(
        "sqrt", [](const Expr &a) { return sqrt(a); }, py::arg("e"),
        "The square root of a symbolic expression");

    py::class_<NonlinearSys>(m, "NonlinearSys", "The nonlinear system x' = f(x, u).")
        .def(
            py::init([](const py::function &f, int64_t dim, int64_t inputs) {
                // f runs once, here, on symbolic states (and inputs).
                if (inputs == 0)
                    return NonlinearSys(
                        [&f](const std::vector<Expr> &x) { return f(x).cast<std::vector<Expr>>(); },
                        dim);
                return NonlinearSys(
                    [&f](const std::vector<Expr> &x, const std::vector<Expr> &u) {
                        return f(x, u).cast<std::vector<Expr>>();
                    },
                    dim, inputs);
            }),
            py::arg("f"), py::arg("dim"), py::arg("inputs") = 0,
            "f(x) (f(x, u) with inputs > 0) returns the dim components of the right-hand side")
        .def_property_readonly("dim", &NonlinearSys::dim, "The number of states n")
        .def_property_readonly("input_dim", &NonlinearSys::input_dim, "The number of inputs m")
        // the linearization and the steps of reach
        .def(
            "linearize",
            [](const NonlinearSys &sys, const Zonotope &R, double time_step,
               const std::optional<Zonotope> &U) { return sys.linearize(R, U, time_step); },
            py::arg("R"), py::arg("time_step"), py::arg("U") = py::none(),
            "The affine system of a step from R with the input set U (CORA's linearize)")
        .def(
            "init_reach",
            [](const NonlinearSys &sys, const Zonotope &R0, const std::optional<Zonotope> &U,
               const std::string &alg, const py::kwargs &kwargs) {
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                // the options as keywords, as LinearSys.init_reach takes them
                return sys.init_reach(
                    R0, U, step_algorithm<alg::NonlinearReach>(alg, options, "init_reach"));
            },
            py::arg("R0"), py::arg("U") = py::none(), py::arg("alg") = "linearization",
            "The first step of reach (options as keywords)")
        .def(
            "post",
            [](const NonlinearSys &sys, const NonlinearStep &step, const std::optional<Zonotope> &U,
               const std::string &alg, const py::kwargs &kwargs) {
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                return sys.post(step, U, step_algorithm<alg::NonlinearReach>(alg, options, "post"));
            },
            py::arg("step"), py::arg("U") = py::none(), py::arg("alg") = "linearization",
            "The step after `step`, with the options of init_reach")
        // reach and the simulations, with keyword arguments
        .def(
            "reach",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                const NonlinearSys &sys = py::cast<const NonlinearSys &>(self);
                return run_with_kwargs<ReachProblem<>, alg::NonlinearReach>(
                    self, "reach", args, kwargs, {},
                    [&](const ReachProblem<> &p, const alg::NonlinearReach &a) {
                        // reach of a nonlinear system with keyword arguments
                        return py::cast(sys.reach(p, a));
                    });
            },
            "reach(initial_set=X0, input_set=U, t_final=T, alg='linearization', time_step=dt, "
            "taylor_terms=4, zonotope_order=50, tensor_order=2, error_order, intermediate_order): "
            "the reachable sets; alg='linearization_adaptive' (zeta_z, ...) chooses the step "
            "sizes itself, and the result has their times")
        // the simulations
        .def(
            "simulate",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                const NonlinearSys &sys = py::cast<const NonlinearSys &>(self);
                return run_with_kwargs<SimulationProblem, alg::NonlinearSimulate>(
                    self, "simulate", args, kwargs, {},
                    [&](const SimulationProblem &p, const alg::NonlinearSimulate &a) {
                        return stack_time(sys.simulate(p, a));
                    });
            },
            "simulate(initial_state=x0 (N, n), t_final=T, time_step=dt, max_step=1e-3): the "
            "states (steps + 1, n, N), time first; classical Runge-Kutta")
        .def(
            "simulate_random",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                // random simulations of the nonlinear system
                const NonlinearSys &sys = py::cast<const NonlinearSys &>(self);
                const int64_t points =
                    py::cast<int64_t>(required(kwargs, "points", "simulate_random"));
                cora::Rng &rng = py::cast<cora::Rng &>(required(kwargs, "rng", "simulate_random"));
                return run_with_kwargs<RandomSimulationProblem, alg::NonlinearSimulate>(
                    self, "simulate_random", args, kwargs, {"points", "rng"},
                    [&](const RandomSimulationProblem &p, const alg::NonlinearSimulate &a) {
                        return stack_time(sys.simulate_random(p, a, points, rng));
                    });
            },
            "simulate_random(initial_set=X0, t_final=T, time_step=dt, points=N, rng=rng)");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
