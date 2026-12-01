// bind_conformance - the Python binding of conformance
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

/// Trajectories, the discrete-time linear system, and conformance and identification.
void bind_conformance(py::module_ &m) {
    py::class_<DataPoints>(m, "DataPoints", "Data points of trajectories, one per row.")
        .def_property_readonly(
            "x", [](const DataPoints &P) { return values(P.x); }, "the states (N, n)")
        .def_property_readonly(
            "x_next", [](const DataPoints &P) { return values(P.x_next); }, "the successors (N, n)")
        // the derivatives and the inputs are absent unless asked
        .def_property_readonly(
            "dx",
            [](const DataPoints &P) {
                return optional_values(P.dx.defined() ? std::optional<Tensor>(P.dx) : std::nullopt);
            },
            "the derivatives (N, n), or None")
        .def_property_readonly(
            "u",
            [](const DataPoints &P) {
                return optional_values(P.u.defined() ? std::optional<Tensor>(P.u) : std::nullopt);
            },
            "the inputs (N, m), or None");
    py::class_<Trajectory>(m, "Trajectory",
                           "Trajectories that share the time points (CORA's trajectory, batched).")
        .def(py::init([](const py::object &u, const py::object &x, const py::object &y,
                         std::vector<double> t, std::optional<double> time_step, std::string name) {
                 // the arrays as they come: torch keeps its device and its gradients
                 return Trajectory(optional_array(u, "u"), optional_array(x, "x"),
                                   optional_array(y, "y"), std::move(t), time_step,
                                   std::move(name));
             }),
             py::arg("u") = py::none(), py::arg("x") = py::none(), py::arg("y") = py::none(),
             py::arg("t") = std::vector<double>(), py::arg("time_step") = py::none(),
             py::arg("name") = "",
             "u (M, K_u, m), x (M, S, K, n), y (M, S, K, p); lower ranks mean one trajectory "
             "(and one realization); t (K) or time_step gives the times")
        // the arrays of the trajectories, as given
        .def_property_readonly(
            "u", [](const Trajectory &T) { return optional_values(T.u()); }, "the inputs, or None")
        .def_property_readonly(
            "x", [](const Trajectory &T) { return optional_values(T.x()); }, "the states, or None")
        .def_property_readonly(
            "y", [](const Trajectory &T) { return optional_values(T.y()); }, "the outputs, or None")
        .def_property_readonly("t", &Trajectory::t, "the time points")
        .def_property_readonly("time_step", &Trajectory::time_step, "the mean time step")
        .def_property_readonly("name", &Trajectory::name, "the name")
        // the counts
        .def_property_readonly("num_trajectories", &Trajectory::num_trajectories,
                               "the number M of trajectories")
        .def_property_readonly("num_samples", &Trajectory::num_samples,
                               "the realizations S of each trajectory")
        .def_property_readonly("num_steps", &Trajectory::num_steps, "the time points K")
        .def_property_readonly("constant_time_step", &Trajectory::constant_time_step,
                               "whether every step equals time_step")
        // the operations of the trajectories
        .def(
            "initial_state", [](const Trajectory &T) { return values(T.initial_state()); },
            "The initial states (M, n)")
        // the points of every time point, and the locations of a hybrid run
        .def(
            "points_at",
            [](const Trajectory &T, int64_t k, bool outputs) {
                return values(T.points_at(k, outputs));
            },
            py::arg("k"), py::arg("outputs") = false,
            "The states (the outputs) of the first realization at time point k, one row per "
            "trajectory (M, n)")
        .def(
            "points",
            [](const Trajectory &T, bool outputs) {
                py::list out;
                for (const Tensor &x : T.points(outputs)) out.append(values(x));
                return out;
            },
            py::arg("outputs") = false, "points_at(0), ..., points_at(K - 1) as a list")
        // the locations of a hybrid run, and building trajectories from points
        .def_property_readonly(
            "locations", [](const Trajectory &T) { return optional_values(T.locations()); },
            "The locations of the points (M, K) of a hybrid run, -1 after it stops; or None")
        .def(
            "with_locations",
            [](const Trajectory &T, const py::object &locations) {
                return T.with_locations(tensor_of(locations, "locations"));
            },
            py::arg("locations"), "The same runs with the locations of their points")
        .def_static(
            "from_points",
            [](const std::vector<py::object> &x, std::vector<double> t,
               std::optional<double> time_step, const std::vector<py::object> &y) {
                // the points per time point, as the rows of C++'s from_points
                std::vector<Tensor> xs, ys;
                for (const py::object &a : x) xs.push_back(point_of(a, "x"));
                for (const py::object &a : y) ys.push_back(point_of(a, "y"));
                return Trajectory::from_points(xs, std::move(t), time_step, ys);
            },
            py::arg("x"), py::arg("t") = std::vector<double>(), py::arg("time_step") = py::none(),
            py::arg("y") = std::vector<py::object>(),
            "Trajectories from the points of each time point (leading dimensions are flattened)")
        .def_static("concat", &Trajectory::concat, py::arg("parts"),
                    "All trajectories as one object, the shorter ones padded with NaN")
        .def("uniform_time_step", &Trajectory::uniform_time_step, py::arg("time_step") = py::none(),
             "The trajectories resampled at the multiples of time_step by linear interpolation")
        .def("data_points", &Trajectory::data_points, py::arg("derivatives") = true,
             "The pairs of successive states with their inputs (and derivatives)");
    // the conformant sets and the cost with its gradient
    py::class_<ConformResult>(m, "ConformResult", "What conform returns.")
        .def_readonly("sets", &ConformResult::sets, "the conformant sets (a ReachProblem)")
        .def_property_readonly(
            "cost", [](const ConformResult &r) { return values(r.cost); },
            "the optimal cost; on torch with the gradient of the optimal value")
        .def_property_readonly(
            "scaling", [](const ConformResult &r) { return values(r.scaling); },
            "the scaling factors of the generators")
        .def_property_readonly(
            "deviations", [](const ConformResult &r) { return values(r.deviations); },
            "y - y_nom (M, S, K, p) of the new centers")
        .def_readonly("feasible", &ConformResult::feasible, "whether conformant sets exist")
        .def_readonly("outliers", &ConformResult::outliers,
                      "the test cases left outside the sets (num_outliers > 0)");
    // the result of the check
    py::class_<ConformCheck>(m, "ConformCheck", "What isconform returns.")
        // conformance synthesis and checking
        .def_readonly("conform", &ConformCheck::conform, "whether every measurement is inside")
        .def_property_readonly(
            "deviations", [](const ConformCheck &c) { return values(c.deviations); },
            "y - y_nom (M, S, K, p)")
        .def_property_readonly(
            "inside", [](const ConformCheck &c) { return values(c.inside); },
            "1 where a measurement is inside (M, S, K)")
        .def("__bool__", [](const ConformCheck &c) { return c.conform; }, "conform");
    // the system and its operations
    py::class_<LinearSysDT>(m, "LinearSysDT",
                            "The system x(k+1) = A x + B u + c + E w, y = C x + D u + k + F v.")
        .def(py::init([](const py::object &A, double time_step, const py::object &B,
                         const py::object &c, const py::object &C, const py::object &D,
                         const py::object &k, const py::object &E, const py::object &F) {
                 // every matrix but A may be absent
                 return LinearSysDT(matrix_of(A, "A"), optional_array(B, "B"),
                                    optional_array(c, "c"), optional_array(C, "C"),
                                    optional_array(D, "D"), optional_array(k, "k"),
                                    optional_array(E, "E"), optional_array(F, "F"), time_step);
             }),
             py::arg("A"), py::arg("time_step"), py::arg("B") = py::none(),
             py::arg("c") = py::none(), py::arg("C") = py::none(), py::arg("D") = py::none(),
             py::arg("k") = py::none(), py::arg("E") = py::none(), py::arg("F") = py::none(),
             "A (n, n), the sampling time, and the optional B, c, C, D, k, E, F")
        // the matrices
        .def_property_readonly(
            "A", [](const LinearSysDT &s) { return values(s.A()); }, "the system matrix")
        .def_property_readonly(
            "B", [](const LinearSysDT &s) { return optional_values(s.B()); }, "B, or None")
        .def_property_readonly(
            "c", [](const LinearSysDT &s) { return optional_values(s.c()); }, "c, or None")
        .def_property_readonly(
            "C", [](const LinearSysDT &s) { return optional_values(s.C()); }, "C, or None")
        .def_property_readonly(
            "D", [](const LinearSysDT &s) { return optional_values(s.D()); }, "D, or None")
        .def_property_readonly(
            "k", [](const LinearSysDT &s) { return optional_values(s.k()); }, "k, or None")
        .def_property_readonly(
            "E", [](const LinearSysDT &s) { return optional_values(s.E()); }, "E, or None")
        .def_property_readonly(
            "F", [](const LinearSysDT &s) { return optional_values(s.F()); }, "F, or None")
        // the sampling time and the dimensions
        .def_property_readonly("time_step", &LinearSysDT::time_step, "the sampling time")
        .def_property_readonly("dim", &LinearSysDT::dim, "the number of states n")
        .def_property_readonly("input_dim", &LinearSysDT::input_dim, "the number of inputs m")
        .def_property_readonly("output_dim", &LinearSysDT::output_dim, "the number of outputs p")
        // runs, sets and the GO model
        .def(
            "simulate",
            [](const LinearSysDT &s, const py::object &x0, double t_final, const py::object &u,
               const py::object &w, const py::object &v) {
                return s.simulate(point_of(x0, "x0"), t_final, optional_array(u, "u"),
                                  optional_array(w, "w"), optional_array(v, "v"));
            },
            py::arg("x0"), py::arg("t_final"), py::arg("u") = py::none(), py::arg("w") = py::none(),
            py::arg("v") = py::none(),
            "Runs from the rows of x0 (M, n): a Trajectory with u, x and y")
        // the reachable sets with the standard algorithm
        .def(
            "reach",
            [](const LinearSysDT &s, const Zonotope &initial_set, double t_final,
               const std::optional<Zonotope> &input_set,
               const std::optional<Zonotope> &disturbance_set,
               const std::optional<Zonotope> &noise_set, const py::object &input,
               int zonotope_order) {
                return s.reach(reach_problem(initial_set, input_set, disturbance_set, noise_set,
                                             input, t_final),
                               alg::DiscreteStandard{.zonotope_order = zonotope_order});
            },
            py::arg("initial_set"), py::arg("t_final"), py::arg("input_set") = py::none(),
            py::arg("disturbance_set") = py::none(), py::arg("noise_set") = py::none(),
            py::arg("input") = py::none(), py::arg("zonotope_order") = 50,
            "The reachable states at the multiples of the sampling time (time_point)")
        // the outputs of those states
        .def(
            "output_set",
            [](const LinearSysDT &s, const ReachSet<> &R, const std::optional<Zonotope> &input_set,
               const std::optional<Zonotope> &noise_set, const py::object &input) {
                return s.output_set(
                    R, reach_problem(std::nullopt, input_set, std::nullopt, noise_set, input, 0.0));
            },
            py::arg("R"), py::arg("input_set") = py::none(), py::arg("noise_set") = py::none(),
            py::arg("input") = py::none(),
            "The output sets of the reachable states R (time_point), as reach was asked")
        // the GO model as a dict
        .def(
            "compute_go",
            [](const LinearSysDT &s, int64_t steps, const py::object &x0, const py::object &u) {
                const GOModel G =
                    s.compute_go(steps, optional_array(x0, "x0"), optional_array(u, "u"));
                py::dict out;
                out["A"] = values(G.A);
                out["B"] =
                    optional_values(G.B.defined() ? std::optional<Tensor>(G.B) : std::nullopt);
                out["C"] = values(G.C);
                out["D"] =
                    optional_values(G.D.defined() ? std::optional<Tensor>(G.D) : std::nullopt);
                out["x"] = optional_values(G.x);
                out["y"] = optional_values(G.y);
                return out;
            },
            py::arg("steps"), py::arg("x0") = py::none(), py::arg("u") = py::none(),
            "The GO matrices A, B, C, D and the nominal run x, y as a dict")
        // identification, a static method
        .def_static(
            "identify",
            [](const Trajectory &trajectories, const std::string &alg,
               std::optional<double> time_step, const py::kwargs &kwargs) {
                // the options of the algorithm are the keywords
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                return LinearSysDT::identify(
                    trajectories, step_algorithm<alg::LinearIdentify>(alg, options, "identify"),
                    time_step);
            },
            py::arg("trajectories"), py::arg("alg") = "dmd", py::arg("time_step") = py::none(),
            "identify(trajectories, alg='dmd' or 'opt', time_step=None, max_iterations=100): the "
            "system [A c B] fit to the states")
        // conformance synthesis and checking
        .def(
            "conform",
            [](const LinearSysDT &s, const Trajectory &test_suite, const Zonotope &initial_set,
               const std::optional<Zonotope> &input_set,
               const std::optional<Zonotope> &disturbance_set,
               const std::optional<Zonotope> &noise_set, double t_final, const std::string &alg,
               const py::kwargs &kwargs) {
                // the options of the algorithm are the keywords
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                return s.conform(test_suite,
                                 reach_problem(initial_set, input_set, disturbance_set, noise_set,
                                               py::none(), t_final),
                                 step_algorithm<alg::Conform>(alg, options, "conform"));
            },
            py::arg("test_suite"), py::arg("initial_set"), py::arg("input_set") = py::none(),
            py::arg("disturbance_set") = py::none(), py::arg("noise_set") = py::none(),
            py::arg("t_final") = 0.0, py::arg("alg") = "white",
            "conform(test_suite, initial_set, input_set, disturbance_set, noise_set, t_final, "
            "constraints='gen', robustness, a_min, a_max, cp_lim, weights): the conformant sets")
        // the check against the sets of a problem
        .def(
            "isconform",
            [](const LinearSysDT &s, const Trajectory &test_suite, const Zonotope &initial_set,
               const std::optional<Zonotope> &input_set,
               const std::optional<Zonotope> &disturbance_set,
               const std::optional<Zonotope> &noise_set, double t_final, Tol tol) {
                return s.isconform(test_suite,
                                   reach_problem(initial_set, input_set, disturbance_set, noise_set,
                                                 py::none(), t_final),
                                   tol);
            },
            py::arg("test_suite"), py::arg("initial_set"), py::arg("input_set") = py::none(),
            py::arg("disturbance_set") = py::none(), py::arg("noise_set") = py::none(),
            py::arg("t_final") = 0.0, py::arg("tol") = py::none(),
            "Whether every measurement lies in its reachable output set (a ConformCheck)");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
