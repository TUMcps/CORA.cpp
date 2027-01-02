// bind_nonlinear_sys - the Python binding of nonlinear sys
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/nonlinear_simulate.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_minkdiff.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_parallelotope.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_projection.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_scaling.h"
#include "cora/dynamics/nonlinear_sys/algorithms/nonlinear_reach.h"
#include "cora/dynamics/nonlinear_sys/algorithms/poly_nonlinear_reach.h"
#include "cora/global/expr.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/stl.h"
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

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A NonlinearSys from Python arguments.
auto aux_from_function(const py::function &f, int64_t dim, int64_t inputs) {
    // f runs once, here, on symbolic states (and inputs).
    if (inputs == 0) {
        return NonlinearSys(
            [&f](const std::vector<Expr> &x) { return f(x).cast<std::vector<Expr>>(); }, dim);
    }
    return NonlinearSys(
        [&f](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return f(x, u).cast<std::vector<Expr>>();
        },
        dim, inputs);
}

/// NonlinearSys `simulate` for Python.
auto aux_simulate(const py::object &self, const py::args &args, const py::kwargs &kwargs) {
    const NonlinearSys &sys = py::cast<const NonlinearSys &>(self);
    return run_with_kwargs<SimulationProblem, alg::NonlinearSimulate>(
        self, "simulate", args, kwargs, {},
        [&](const SimulationProblem &p, const alg::NonlinearSimulate &a) {
            return py::cast(sys.simulate(p, a));
        });
}

/// NonlinearSys `simulate_random` for Python.
auto aux_simulate_random(const py::object &self, const py::args &args, const py::kwargs &kwargs) {
    // random simulations from points of the sets of the problem of reach
    const NonlinearSys &sys = py::cast<const NonlinearSys &>(self);
    return run_simulate_random<alg::NonlinearSimulateRandom>(
        self, args, kwargs,
        [&](const ReachProblem<Set> &p, const alg::NonlinearSimulateRandom &a, int64_t num_samples,
            cora::Rng *rng) {
            return py::cast(rng ? sys.simulate_random(p, a, num_samples, *rng)
                                : sys.simulate_random(p, a, num_samples));
        });
}

/// NonlinearSys `linearize` for Python.
auto aux_linearize(const NonlinearSys &sys, const Zonotope &R, double time_step,
                   const std::optional<Zonotope> &U) {
    return sys.linearize(R, U, time_step);
}

/// NonlinearSys `reach` for Python: the set stays in the class of the initial set.
auto aux_reach(const py::object &self, const py::args &args, const py::kwargs &kwargs) {
    const NonlinearSys &sys = py::cast<const NonlinearSys &>(self);
    // a polytope as the initial set: the inner approximation, whose algorithm is the default
    const py::object X0 = initial_set_argument(args, kwargs);
    if (!X0.is_none() && py::isinstance<sets::Polytope>(X0)) {
        py::kwargs named;
        for (const auto &item : kwargs) {
            named[item.first] = item.second;
        }
        if (args.size() < 2 && !named.contains("alg")) {
            named["alg"] = "inner_minkdiff";
        }
        return run_with_kwargs<ReachProblem<Polytope>,
                               std::variant<alg::InnerMinkdiff, alg::InnerScaling,
                                            alg::InnerProjection, alg::InnerParallelotope>>(
            self, "reach", args, named, {}, [&](const ReachProblem<Polytope> &p, const auto &a) {
                return py::cast(sys.reach(p, a));
            });
    }
    return run_reach_by_set<alg::NonlinearReachOperations, alg::NonlinearReach,
                            alg::PolyNonlinearReachAll>(self, "its steps", args, kwargs,
                                                        [&](const auto &p, const auto &a) {
                                                            // the reach of the class of X0
                                                            return py::cast(sys.reach(p, a));
                                                        });
}

/// NonlinearSys `verify` for Python: the arguments of reach with the formula second (or spec=) and
/// the keyword method.
auto aux_verify(const py::object &self, const py::args &args, const py::kwargs &kwargs) {
    // the formula and the method out of the arguments, the rest are those of reach
    py::list rest;
    py::object spec = kwargs.contains("spec") ? py::object(kwargs["spec"]) : py::object(py::none());
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (i == 1 && spec.is_none()) {
            spec = args[i];
        } else {
            rest.append(args[i]);
        }
    }
    py::kwargs others;
    for (const auto &item : kwargs) {
        const std::string key = py::cast<std::string>(item.first);
        if (key != "spec" && key != "method") {
            others[item.first] = item.second;
        }
    }
    const std::string method =
        kwargs.contains("method") ? py::cast<std::string>(kwargs["method"]) : std::string("rtl");
    // the reachable set, model checked
    const py::object R = aux_reach(self, py::reinterpret_borrow<py::args>(py::tuple(rest)), others);
    const specification::Stl &phi = py::cast<const specification::Stl &>(spec);
    if (py::isinstance<ReachSet<>>(R)) {
        return phi.model_check_reach_set(py::cast<const ReachSet<> &>(R), method);
    }
    return phi.model_check_reach_set(py::cast<const ReachSet<sets::PolyZonotope> &>(R), method);
}

/// NonlinearSys `init_reach` for Python.
auto aux_init_reach(const NonlinearSys &sys, const Zonotope &R0, const std::optional<Zonotope> &U,
                    const std::string &alg, const py::kwargs &kwargs) {
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    // the options as keywords, as LinearSys.init_reach takes them
    return sys.init_reach(R0, U, step_algorithm<alg::NonlinearReach>(alg, options));
}

/// NonlinearSys `post` for Python.
auto aux_post(const NonlinearSys &sys, const NonlinearStep &step, const std::optional<Zonotope> &U,
              const std::string &alg, const py::kwargs &kwargs) {
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    return sys.post(step, U, step_algorithm<alg::NonlinearReach>(alg, options));
}

/// NonlinearSys `isequal` against a linear system.
bool aux_isequal_linear(const NonlinearSys &a, const LinearSys &b, Tol tol) {
    return a.isequal(b, tol);
}

/// The functions as members, under numpy's names: np.sin(e) of an object calls e.sin().
void aux_expr_numpy(py::class_<Expr> &cls) {
    const std::vector<std::pair<const char *, Expr (*)(const Expr &)>> functions = {
        {"sin", [](const Expr &e) { return sin(e); }},
        {"cos", [](const Expr &e) { return cos(e); }},
        {"tan", [](const Expr &e) { return tan(e); }},
        {"exp", [](const Expr &e) { return exp(e); }},
        {"log", [](const Expr &e) { return log(e); }},
        {"sqrt", [](const Expr &e) { return sqrt(e); }},
        {"sinh", [](const Expr &e) { return sinh(e); }},
        {"cosh", [](const Expr &e) { return cosh(e); }},
        {"tanh", [](const Expr &e) { return tanh(e); }},
        {"arcsin", [](const Expr &e) { return asin(e); }},
        {"arccos", [](const Expr &e) { return acos(e); }},
        {"arctan", [](const Expr &e) { return atan(e); }},
        {"arcsinh", [](const Expr &e) { return asinh(e); }},
        {"arccosh", [](const Expr &e) { return acosh(e); }},
        {"arctanh", [](const Expr &e) { return atanh(e); }}};
    for (const auto &[name, f] : functions) {
        cls.def(name, f, "The function of the expression, which numpy's of the same name calls.");
    }
}

/// What an expression cannot do, with the way out: it has no value while a function is traced.
void aux_expr_refusals(py::class_<Expr> &cls) {
    cls.def(
        "__float__",
        [](const Expr &) -> double {
            CORA_FAIL(Error::wrong_value, "the state is a symbol here, not a number: use numpy or "
                                          "cora.tensor for sin, cos, exp, ... instead of math");
        },
        "Refused: an expression is no number.");
    for (const char *op : {"__lt__", "__le__", "__gt__", "__ge__", "__bool__"}) {
        cls.def(
            op,
            [](const Expr &, const py::args &) -> bool {
                CORA_FAIL(Error::wrong_value,
                          "a function of the dynamics cannot branch on the state, which "
                          "is a symbol here: model the branches as the locations of a "
                          "HybridAutomaton");
            },
            "Refused: an expression is neither true nor false.");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The dynamics as symbolic expressions: `x` is a list of Expr, `f(x)` a list of Expr or numbers.
void bind_nonlinear_sys(py::module_ &m) {
    // Linearized ----------------------------------------------------------------------------------

    py::class_<Linearized>(m, "Linearized", docs::Linearized)
        .def_property_readonly(
            "x_star", [](const Linearized &l) { return values(l.x_star); }, docs::Linearized_x_star)
        .def_property_readonly(
            "u_star", [](const Linearized &l) { return values(l.u_star); }, docs::Linearized_u_star)
        .def_property_readonly(
            "f0", [](const Linearized &l) { return values(l.f0); }, docs::Linearized_f0)
        .def_readonly("sys", &Linearized::sys, docs::Linearized_sys)
        .def_readonly("U", &Linearized::U, docs::Linearized_U)
        .def_property_readonly(
            "u_const", [](const Linearized &l) { return values(l.u_const); },
            docs::Linearized_u_const);


    // NonlinearStep -------------------------------------------------------------------------------

    py::class_<NonlinearStep>(m, "NonlinearStep", docs::NonlinearStep)
        .def_readonly("time_interval", &NonlinearStep::time_interval,
                      docs::NonlinearStep_time_interval)
        .def_readonly("time_point", &NonlinearStep::time_point, docs::NonlinearStep_time_point)
        .def_property_readonly(
            "error", [](const NonlinearStep &s) { return values(s.error.squeeze(-1)); },
            docs::NonlinearStep_error);


    // Expr ----------------------------------------------------------------------------------------

    py::class_<Expr> expr(m, "Expr", docs::Expr);
    aux_expr_numpy(expr);
    aux_expr_refusals(expr);
    expr.def(py::init<double>(), py::arg("value"))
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
             py::arg("x"), docs::Expr_eval)
        .def("is_zero", &Expr::is_zero, docs::Expr_is_zero);
    py::implicitly_convertible<double, Expr>();
    py::implicitly_convertible<int, Expr>();
    m.def("sin", [](const Expr &a) { return sin(a); }, py::arg("e"), docs::sin);
    m.def("cos", [](const Expr &a) { return cos(a); }, py::arg("e"), docs::cos);
    m.def("exp", [](const Expr &a) { return exp(a); }, py::arg("e"), docs::exp);
    m.def("tan", [](const Expr &a) { return tan(a); }, py::arg("e"), docs::tan);
    m.def("log", [](const Expr &a) { return log(a); }, py::arg("e"), docs::log);
    m.def("asin", [](const Expr &a) { return asin(a); }, py::arg("e"), docs::asin);
    m.def("acos", [](const Expr &a) { return acos(a); }, py::arg("e"), docs::acos);
    m.def("atan", [](const Expr &a) { return atan(a); }, py::arg("e"), docs::atan);
    m.def("sinh", [](const Expr &a) { return sinh(a); }, py::arg("e"), docs::sinh);
    m.def("cosh", [](const Expr &a) { return cosh(a); }, py::arg("e"), docs::cosh);
    m.def("tanh", [](const Expr &a) { return tanh(a); }, py::arg("e"), docs::tanh);
    m.def("asinh", [](const Expr &a) { return asinh(a); }, py::arg("e"), docs::asinh);
    m.def("acosh", [](const Expr &a) { return acosh(a); }, py::arg("e"), docs::acosh);
    m.def("atanh", [](const Expr &a) { return atanh(a); }, py::arg("e"), docs::atanh);
    m.def("substitute",
          py::overload_cast<const std::vector<Expr> &, const std::vector<Expr> &>(
              &tensor::substitute),
          py::arg("f"), py::arg("values"), docs::substitute_vectorExpr_vectorExpr);
    m.def("sqrt", [](const Expr &a) { return sqrt(a); }, py::arg("e"), docs::sqrt);

    py::class_<NonlinearSys, ContDynamics> cls(m, "NonlinearSys", docs::NonlinearSys);
    def_equality(cls, docs::NonlinearSys_isequal_NonlinearSys_Tol)
        .def("isequal", &aux_isequal_linear, py::arg("other"), py::arg("tol") = py::none(),
             docs::NonlinearSys_isequal_LinearSys_Tol);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init(&aux_from_function), py::arg("f"), py::arg("dim"), py::arg("inputs") = 0,
            docs::NonlinearSys_NonlinearSys_InputVectorField_int64t_int64t);


    // Simulation ----------------------------------------------------------------------------------

    cls.def("simulate", &aux_simulate,
            docs::NonlinearSys_simulate_SimulationProblem_NonlinearSimulate)
        .def("simulate_random", &aux_simulate_random,
             docs::NonlinearSys_simulate_random_ReachProblemSet_NonlinearSimulateRandom_int64t_Rng);


    // Reachability --------------------------------------------------------------------------------

    cls.def("linearize", &aux_linearize, py::arg("R"), py::arg("time_step"),
            py::arg("U") = py::none(), docs::NonlinearSys_linearize)
        .def("reach", &aux_reach, docs::NonlinearSys_reach_ReachProblem_ReachOfNonlinearSys)
        .def("init_reach", &aux_init_reach, py::arg("R0"), py::arg("U") = py::none(),
             py::arg("alg") = "linearization",
             docs::NonlinearSys_init_reach_Zonotope_optionalZonotope_NonlinearReach)
        .def("post", &aux_post, py::arg("step"), py::arg("U") = py::none(),
             py::arg("alg") = "linearization",
             docs::NonlinearSys_post_NonlinearStep_optionalZonotope_NonlinearReach);


    // Verification --------------------------------------------------------------------------------

    cls.def("verify", &aux_verify, docs::NonlinearSys_verify)
        .def("falsify", &falsify_of<NonlinearSys>, py::arg("specs"), py::arg("initial_set"),
             py::arg("t_final"), py::arg("input_set") = py::none(), py::arg("t_start") = 0.0,
             py::arg("input") = py::none(), py::arg("algorithm") = "single_opt",
             py::arg("max_time") = 600.0, py::arg("n_const_inp") = py::none(),
             py::arg("time_step") = py::none(), py::arg("big_m") = 1000.0,
             docs::falsify_NonlinearSys_FalsifyProblem_vectorSpecification_FalsifyOptions);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
