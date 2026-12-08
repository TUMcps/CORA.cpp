// bind_nonlinear_sys - the Python binding of nonlinear sys
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/nonlinear_reach.h"
#include "cora/cont_dynamics/algorithms/nonlinear_simulate.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/expr.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat


// ===========================================  MAIN  =========================================== //

/// The dynamics as symbolic expressions: `x` is a list of Expr, `f(x)` a list of Expr or numbers.
void bind_nonlinear_sys(py::module_ &m) {
    // the results of the steps
    py::class_<Linearized>(m, "Linearized", docs::Linearized)
        .def_property_readonly(
            "x_star", [](const Linearized &l) { return values(l.x_star); }, docs::Linearized_x_star)
        .def_property_readonly(
            "u_star", [](const Linearized &l) { return values(l.u_star); }, docs::Linearized_u_star)
        .def_property_readonly(
            "f0", [](const Linearized &l) { return values(l.f0); }, docs::Linearized_f0)
        // the affine system and its input
        .def_readonly("sys", &Linearized::sys, docs::Linearized_sys)
        .def_readonly("U", &Linearized::U, docs::Linearized_U)
        .def_property_readonly(
            "u_const", [](const Linearized &l) { return values(l.u_const); },
            docs::Linearized_u_const);
    // one step of reach
    py::class_<NonlinearStep>(m, "NonlinearStep", docs::NonlinearStep)
        .def_readonly("time_interval", &NonlinearStep::time_interval,
                      docs::NonlinearStep_time_interval)
        .def_readonly("time_point", &NonlinearStep::time_point, docs::NonlinearStep_time_point)
        .def_property_readonly(
            "error", [](const NonlinearStep &s) { return values(s.error.squeeze(-1)); },
            docs::NonlinearStep_error);
    py::class_<Expr>(m, "Expr", docs::Expr)
        .def(py::init<double>(), py::arg("value"))
        // the variables, the arithmetic and the derivative
        .def_static("var", &Expr::var, py::arg("i"), docs::Expr_var)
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
        .def("diff", &Expr::diff, py::arg("i"), docs::Expr_diff)
        .def("eval", py::overload_cast<const std::vector<double> &>(&Expr::eval, py::const_),
             py::arg("x"), docs::Expr_eval);
    py::implicitly_convertible<double, Expr>();
    // numbers convert to expressions
    py::implicitly_convertible<int, Expr>();
    // the functions of expressions
    m.def("sin", [](const Expr &a) { return sin(a); }, py::arg("e"), docs::sin);
    m.def("cos", [](const Expr &a) { return cos(a); }, py::arg("e"), docs::cos);
    m.def("exp", [](const Expr &a) { return exp(a); }, py::arg("e"), docs::exp);
    // tan and log
    m.def("tan", [](const Expr &a) { return tan(a); }, py::arg("e"), docs::tan);
    m.def("log", [](const Expr &a) { return log(a); }, py::arg("e"), docs::log);
    // the inverse functions and the hyperbolic ones
    m.def("asin", [](const Expr &a) { return asin(a); }, py::arg("e"), docs::asin);
    // the rest, one by one
    m.def("acos", [](const Expr &a) { return acos(a); }, py::arg("e"), docs::acos);
    m.def("atan", [](const Expr &a) { return atan(a); }, py::arg("e"), docs::atan);
    // the hyperbolic functions
    m.def("sinh", [](const Expr &a) { return sinh(a); }, py::arg("e"), docs::sinh);
    m.def("cosh", [](const Expr &a) { return cosh(a); }, py::arg("e"), docs::cosh);
    m.def("tanh", [](const Expr &a) { return tanh(a); }, py::arg("e"), docs::tanh);
    // the inverse hyperbolic functions
    m.def("asinh", [](const Expr &a) { return asinh(a); }, py::arg("e"), docs::asinh);
    m.def("acosh", [](const Expr &a) { return acosh(a); }, py::arg("e"), docs::acosh);
    m.def("atanh", [](const Expr &a) { return atanh(a); }, py::arg("e"), docs::atanh);
    m.def("sqrt", [](const Expr &a) { return sqrt(a); }, py::arg("e"), docs::sqrt);

    py::class_<NonlinearSys>(m, "NonlinearSys", docs::NonlinearSys)
        .def(
            py::init([](const py::function &f, int64_t dim, int64_t inputs) {
                // f runs once, here, on symbolic states (and inputs).
                if (inputs == 0) {
                    return NonlinearSys(
                        [&f](const std::vector<Expr> &x) { return f(x).cast<std::vector<Expr>>(); },
                        dim);
                }
                return NonlinearSys(
                    [&f](const std::vector<Expr> &x, const std::vector<Expr> &u) {
                        return f(x, u).cast<std::vector<Expr>>();
                    },
                    dim, inputs);
            }),
            py::arg("f"), py::arg("dim"), py::arg("inputs") = 0, docs::NonlinearSys_NonlinearSys_2)
        .def_property_readonly("dim", &NonlinearSys::dim, docs::NonlinearSys_dim)
        .def_property_readonly("input_dim", &NonlinearSys::input_dim, docs::NonlinearSys_input_dim)
        // the linearization and the steps of reach
        .def(
            "linearize",
            [](const NonlinearSys &sys, const Zonotope &R, double time_step,
               const std::optional<Zonotope> &U) { return sys.linearize(R, U, time_step); },
            py::arg("R"), py::arg("time_step"), py::arg("U") = py::none(),
            docs::NonlinearSys_linearize)
        .def(
            "init_reach",
            [](const NonlinearSys &sys, const Zonotope &R0, const std::optional<Zonotope> &U,
               const std::string &alg, const py::kwargs &kwargs) {
                py::dict options;
                for (const auto &item : kwargs) {
                    options[item.first] = item.second;
                }
                // the options as keywords, as LinearSys.init_reach takes them
                return sys.init_reach(
                    R0, U, step_algorithm<alg::NonlinearReach>(alg, options, "init_reach"));
            },
            py::arg("R0"), py::arg("U") = py::none(), py::arg("alg") = "linearization",
            docs::NonlinearSys_init_reach)
        .def(
            "post",
            [](const NonlinearSys &sys, const NonlinearStep &step, const std::optional<Zonotope> &U,
               const std::string &alg, const py::kwargs &kwargs) {
                py::dict options;
                for (const auto &item : kwargs) {
                    options[item.first] = item.second;
                }
                return sys.post(step, U, step_algorithm<alg::NonlinearReach>(alg, options, "post"));
            },
            py::arg("step"), py::arg("U") = py::none(), py::arg("alg") = "linearization",
            docs::NonlinearSys_post)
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
            docs::NonlinearSys_reach)
        // the simulations
        .def(
            "simulate",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                const NonlinearSys &sys = py::cast<const NonlinearSys &>(self);
                return run_with_kwargs<SimulationProblem, alg::NonlinearSimulate>(
                    self, "simulate", args, kwargs, {},
                    [&](const SimulationProblem &p, const alg::NonlinearSimulate &a) {
                        return py::cast(sys.simulate(p, a));
                    });
            },
            docs::NonlinearSys_simulate)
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
                        return py::cast(sys.simulate_random(p, a, points, rng));
                    });
            },
            docs::NonlinearSys_simulate_random);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
