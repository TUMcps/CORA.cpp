// bind_nonlinear_sys_dt - the Python binding of nonlinear sys dt
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_observe.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_reach.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A NonlinearSysDT from Python arguments.
auto aux_from_functions(const py::function &f, int64_t dim, double time_step, int64_t inputs,
                        const std::optional<py::function> &g, int64_t outputs) {
    // f (and g) run once, here, on symbolic states and inputs
    const auto rows = [](const py::function &fn) {
        return [fn](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return (u.empty() ? fn(x) : fn(x, u)).cast<std::vector<Expr>>();
        };
    };
    if (!g) {
        return NonlinearSysDT(rows(f), dim, inputs, time_step);
    }
    return NonlinearSysDT(rows(f), dim, inputs, time_step, rows(*g), outputs);
}

/// NonlinearSysDT `next_state` for Python.
auto aux_next_state(const NonlinearSysDT &sys, const py::object &x, const py::object &u) {
    // f at the rows of x, with the input
    return values(sys.next_state(
        point_of(x, "x"), u.is_none() ? std::nullopt : std::optional<Tensor>(point_of(u, "u"))));
}

/// NonlinearSysDT `output` for Python.
auto aux_output(const NonlinearSysDT &sys, const py::object &x, const py::object &u) {
    return values(sys.output(point_of(x, "x"),
                             u.is_none() ? std::nullopt : std::optional<Tensor>(point_of(u, "u"))));
    // g is read the same way
}

/// NonlinearSysDT `simulate` for Python.
auto aux_simulate(const NonlinearSysDT &sys, const py::object &initial_state, double t_final,
                  const py::object &input, const py::object &input_signal, bool with_output) {
    SimulationProblem p{.initial_state = point_of(initial_state, "initial_state"),
                        .t_final = t_final,
                        .with_output = with_output};
    if (!input.is_none()) {
        p.input = point_of(input, "input");
    }
    if (!input_signal.is_none()) {
        // one input (N, m) or (m) per step
        std::vector<Tensor> signal;
        for (const py::handle &u : input_signal) {
            signal.push_back(point_of(u, "input_signal"));
        }
        p.input_signal = std::move(signal);
    }
    return sys.simulate(p);
}

/// NonlinearSysDT `output_set` for Python, of a zonotope or a polynomial zonotope S.
template <class S>
auto aux_output_set(const NonlinearSysDT &sys, const S &R, const std::optional<Zonotope> &U,
                    const py::kwargs &kwargs) {
    // the options are the keywords
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    return sys.output_set(R, U,
                          std::get<alg::DiscreteLinearization>(
                              step_algorithm<alg::DiscreteReach>("linearization", options)));
}

/// NonlinearSysDT `output_set` for Python, of the reachable sets of the class S.
template <class S>
auto aux_output_set_of_reach_set(const NonlinearSysDT &sys, const ReachSet<S> &R,
                                 const ReachProblem<S> &problem, const py::kwargs &kwargs) {
    // the outputs at every time point of R, the options as keywords
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    return sys.output_set(R, problem,
                          std::get<alg::DiscreteLinearization>(
                              step_algorithm<alg::DiscreteReach>("linearization", options)));
}

/// NonlinearSysDT `reach` for Python: the set stays in the class of the initial set.
auto aux_reach(const py::object &self, const py::args &args, const py::kwargs &kwargs) {
    // the problem and the options are read from the keywords
    const NonlinearSysDT &sys = py::cast<const NonlinearSysDT &>(self);
    return run_reach_by_set<alg::DiscreteLinearizationOperations, alg::DiscreteReach,
                            alg::DiscreteReach>(
        self, "its steps", args, kwargs, [&](const auto &p, const alg::DiscreteReach &a) {
            return py::cast(sys.reach(p, std::get<alg::DiscreteLinearization>(a)));
        });
}

/// NonlinearSysDT `post` for Python, from a zonotope or a polynomial zonotope S.
template <class S>
auto aux_post(const NonlinearSysDT &sys, const S &R, const std::optional<Zonotope> &U,
              const py::kwargs &kwargs) {
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    return sys.post(R, U,
                    std::get<alg::DiscreteLinearization>(
                        step_algorithm<alg::DiscreteReach>("linearization", options)));
    // the output set takes the same options
}

/// NonlinearSysDT `observe` for Python: the problem as keywords, the observer by name, and the
/// tensor and error order of its linearizations.
auto aux_observe(const NonlinearSysDT &sys, const py::object &initial_set,
                 const py::object &measurements, const py::object &disturbance_set,
                 const py::object &noise_set, const py::object &input, const std::string &alg,
                 int tensor_order, int error_order, const py::kwargs &kwargs) {
    const cora::detail::NamedCall call("NonlinearSysDT.observe"); // the messages name the call
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    alg::DiscreteLinearization lin;
    lin.tensor_order = tensor_order;
    lin.error_order = error_order;
    return sys.observe(
        observe_problem(initial_set, measurements, disturbance_set, noise_set, input),
        step_algorithm<alg::LinearObserve>(alg, options), lin);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The discrete-time nonlinear systems x(k+1) = f(x, u), y = g(x, u).
void bind_nonlinear_sys_dt(py::module_ &m) {
    py::class_<NonlinearSysDT, DiscDynamics> cls(m, "NonlinearSysDT", docs::NonlinearSysDT);


    // Construction --------------------------------------------------------------------------------

    cls.def(
        py::init(&aux_from_functions), py::arg("f"), py::arg("dim"), py::arg("time_step"),
        py::arg("inputs") = 0, py::arg("g") = py::none(), py::arg("outputs") = 0,
        docs::
            NonlinearSysDT_NonlinearSysDT_InputVectorField_int64t_int64t_double_InputVectorField_int64t);


    // Basic ---------------------------------------------------------------------------------------

    cls.def("next_state", &aux_next_state, py::arg("x"), py::arg("u") = py::none(),
            docs::NonlinearSysDT_next_state)
        .def("output", &aux_output, py::arg("x"), py::arg("u") = py::none(),
             docs::NonlinearSysDT_output);


    // Operations ----------------------------------------------------------------------------------

    cls.def("falsify", &falsify_of<NonlinearSysDT>, py::arg("specs"), py::arg("initial_set"),
            py::arg("t_final"), py::arg("input_set") = py::none(), py::arg("t_start") = 0.0,
            py::arg("input") = py::none(), py::arg("algorithm") = "single_opt",
            py::arg("max_time") = 600.0, py::arg("n_const_inp") = py::none(),
            py::arg("time_step") = py::none(), py::arg("big_m") = 1000.0,
            docs::falsify_NonlinearSysDT_FalsifyProblem_vectorSpecification_FalsifyOptions)
        .def("observe", &aux_observe, py::arg("initial_set"), py::arg("measurements"),
             py::arg("disturbance_set") = py::none(), py::arg("noise_set") = py::none(),
             py::arg("input") = py::none(), py::arg("alg") = "frad_a", py::arg("tensor_order") = 2,
             py::arg("error_order") = 1, docs::NonlinearSysDT_observe);


    // Simulation ----------------------------------------------------------------------------------

    cls.def("simulate", &aux_simulate, py::arg("initial_state"), py::arg("t_final"),
            py::arg("input") = py::none(), py::arg("input_signal") = py::none(),
            py::arg("with_output") = false, docs::NonlinearSysDT_simulate);


    // Reachability --------------------------------------------------------------------------------

    cls.def("output_set", &aux_output_set<Zonotope>, py::arg("R"), py::arg("U") = py::none(),
            docs::NonlinearSysDT_output_set_Zonotope_optionalZonotope_DiscreteLinearization)
        .def("output_set", &aux_output_set<PolyZonotope>, py::arg("R"), py::arg("U") = py::none(),
             docs::NonlinearSysDT_output_set_PolyZonotope_optionalZonotope_DiscreteLinearization)
        .def("output_set", &aux_output_set_of_reach_set<Zonotope>, py::arg("R"), py::arg("problem"),
             docs::NonlinearSysDT_output_set_ReachSet_ReachProblem_DiscreteLinearization)
        .def(
            "output_set", &aux_output_set_of_reach_set<PolyZonotope>, py::arg("R"),
            py::arg("problem"),
            docs::
                NonlinearSysDT_output_set_ReachSetPolyZonotope_ReachProblemPolyZonotope_DiscreteLinearization)
        .def("reach", &aux_reach, docs::NonlinearSysDT_reach_ReachProblem_ReachOfNonlinearSysDT)
        .def("post", &aux_post<Zonotope>, py::arg("R"), py::arg("U") = py::none(),
             docs::NonlinearSysDT_post_Zonotope_optionalZonotope_DiscreteLinearization)
        .def("post", &aux_post<PolyZonotope>, py::arg("R"), py::arg("U") = py::none(),
             docs::NonlinearSysDT_post_PolyZonotope_optionalZonotope_DiscreteLinearization);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
