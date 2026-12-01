// bind_nonlinear_sys_dt - the Python binding of nonlinear sys dt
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

/// The discrete-time nonlinear systems x(k+1) = f(x, u), y = g(x, u).
void bind_nonlinear_sys_dt(py::module_ &m) {
    py::class_<NonlinearSysDT>(m, "NonlinearSysDT",
                               "The discrete-time nonlinear system x(k+1) = f(x(k), u(k)).")
        .def(py::init([](const py::function &f, int64_t dim, double time_step, int64_t inputs,
                         const std::optional<py::function> &g, int64_t outputs) {
                 // f (and g) run once, here, on symbolic states and inputs
                 const auto rows = [](const py::function &fn) {
                     return [fn](const std::vector<Expr> &x, const std::vector<Expr> &u) {
                         return (u.empty() ? fn(x) : fn(x, u)).cast<std::vector<Expr>>();
                     };
                 };
                 if (!g) return NonlinearSysDT(rows(f), dim, inputs, time_step);
                 return NonlinearSysDT(rows(f), dim, inputs, time_step, rows(*g), outputs);
             }),
             py::arg("f"), py::arg("dim"), py::arg("time_step"), py::arg("inputs") = 0,
             py::arg("g") = py::none(), py::arg("outputs") = 0,
             "f(x) (f(x, u) with inputs > 0) returns the dim components of the step map; g the "
             "output equation of `outputs` components (default y = x)")
        .def_property_readonly("dim", &NonlinearSysDT::dim, "The number of states n")
        .def_property_readonly("input_dim", &NonlinearSysDT::input_dim, "The number of inputs m")
        .def_property_readonly("output_dim", &NonlinearSysDT::output_dim, "The number of outputs")
        .def_property_readonly("time_step", &NonlinearSysDT::time_step, "The sampling time")
        .def(
            "next_state",
            [](const NonlinearSysDT &sys, const py::object &x, const py::object &u) {
                // f at the rows of x, with the input
                return values(sys.next_state(
                    point_of(x, "x"),
                    u.is_none() ? std::nullopt : std::optional<Tensor>(point_of(u, "u"))));
            },
            py::arg("x"), py::arg("u") = py::none(), "f at the rows x (N, n) and the input u")
        .def(
            "output",
            [](const NonlinearSysDT &sys, const py::object &x, const py::object &u) {
                return values(sys.output(point_of(x, "x"),
                                         u.is_none() ? std::nullopt
                                                     : std::optional<Tensor>(point_of(u, "u"))));
                // g is read the same way
            },
            py::arg("x"), py::arg("u") = py::none(), "g at the rows x (N, n) and the input u")
        .def(
            "post",
            [](const NonlinearSysDT &sys, const Zonotope &R, const std::optional<Zonotope> &U,
               const py::kwargs &kwargs) {
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                return sys.post(
                    R, U,
                    std::get<alg::DiscreteLinearization>(
                        step_algorithm<alg::DiscreteReach>("linearization", options, "post")));
                // the output set takes the same options
            },
            py::arg("R"), py::arg("U") = py::none(),
            "The step from R with the input set U (options as keywords): (the set after it, the "
            "error)")
        .def(
            "output_set",
            [](const NonlinearSysDT &sys, const Zonotope &R, const std::optional<Zonotope> &U,
               const py::kwargs &kwargs) {
                // the options are the keywords
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                return sys.output_set(
                    R, U,
                    std::get<alg::DiscreteLinearization>(step_algorithm<alg::DiscreteReach>(
                        "linearization", options, "output_set")));
            },
            py::arg("R"), py::arg("U") = py::none(),
            "The set of the outputs over R and U (options as keywords): (the outputs, the error)")
        .def(
            "output_set",
            [](const NonlinearSysDT &sys, const ReachSet<> &R, const ReachProblem<> &problem,
               const py::kwargs &kwargs) {
                // the outputs at every time point of R, the options as keywords
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                return sys.output_set(
                    R, problem,
                    std::get<alg::DiscreteLinearization>(step_algorithm<alg::DiscreteReach>(
                        "linearization", options, "output_set")));
            },
            py::arg("R"), py::arg("problem"),
            "The output sets of the reachable sets R of problem (options as keywords)")
        .def(
            "reach",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                // the problem and the options are read from the keywords
                const NonlinearSysDT &sys = py::cast<const NonlinearSysDT &>(self);
                return run_with_kwargs<ReachProblem<>, alg::DiscreteReach>(
                    self, "reach", args, kwargs, {},
                    [&](const ReachProblem<> &p, const alg::DiscreteReach &a) {
                        return py::cast(sys.reach(p, std::get<alg::DiscreteLinearization>(a)));
                    });
            },
            "reach(initial_set=X0, input_set=U, t_final=T, zonotope_order=50, tensor_order=2, "
            "error_order=1, tensor_order_output=2, compute_output_set=True): the states at the "
            "multiples of the sampling time (time_point), with their errors (error)")
        // the trajectories, with the input as an array or a list of arrays
        .def(
            "simulate",
            [](const NonlinearSysDT &sys, const py::object &initial_state, double t_final,
               const py::object &input, const py::object &input_signal,
               bool with_output) -> std::map<std::string, py::object> {
                SimulationProblem p{.initial_state = point_of(initial_state, "initial_state"),
                                    .t_final = t_final,
                                    .with_output = with_output};
                if (!input.is_none()) p.input = point_of(input, "input");
                if (!input_signal.is_none()) {
                    // one input (N, m) or (m) per step
                    std::vector<Tensor> signal;
                    for (const py::handle &u : input_signal)
                        signal.push_back(point_of(u, "input_signal"));
                    p.input_signal = std::move(signal);
                }
                // the points per time point, as arrays (K, N, n)
                const Trajectory T = sys.simulate(p);
                std::map<std::string, py::object> out;
                std::vector<Tensor> xs, ys;
                for (int64_t k = 0; k < T.num_steps(); ++k) {
                    xs.push_back(T.points_at(k));
                    if (with_output) ys.push_back(T.points_at(k, true));
                }
                out["x"] = stack_time(xs);
                if (with_output) out["y"] = stack_time(ys);
                return out;
            },
            py::arg("initial_state"), py::arg("t_final"), py::arg("input") = py::none(),
            py::arg("input_signal") = py::none(), py::arg("with_output") = false,
            "simulate(initial_state (N, n), t_final, input=u or (N, m), input_signal=[u_0, ...], "
            "with_output=False): {'x': states (steps + 1, N, n), time first, 'y': the outputs}");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
