// bind_linear_sys - the Python binding of linear sys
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

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The linear reach algorithm named `name`, filled from kwargs.
alg::LinearReach linear_reach_algorithm(const std::string &name, py::dict kwargs,
                                        const std::string &where) {
    return step_algorithm<alg::LinearReach>(name, std::move(kwargs), where);
}

/// The result structs of the steps of a linear system, with their sets as properties.
py::class_<CanonicalForm> bind_linear_steps(py::module_ &m) {
    // its system is added once LinearSys is bound
    py::class_<CanonicalForm> canonical(m, "CanonicalForm",
                                        "A system in canonical form with its input.");
    canonical.def_readonly("U", &CanonicalForm::U, "The centered input set in the state space")
        .def_property_readonly(
            "u", [](const CanonicalForm &c) { return matrix(c.u); },
            "The constant input per step (n, steps)");
    py::class_<HomogeneousSolution>(m, "HomogeneousSolution", "The homogeneous solution of a step.")
        .def_readonly("time_point", &HomogeneousSolution::time_point, "The set at the end")
        .def_readonly("time_interval", &HomogeneousSolution::time_interval, "The set over the step")
        .def_readonly("state_curvature", &HomogeneousSolution::state_curvature, "F X");
    // the solutions of a step
    py::class_<ConstantSolution>(m, "ConstantSolution", "The solution of a constant input.")
        .def_readonly("time_point", &ConstantSolution::time_point, "The set at the end")
        .def_readonly("input_curvature", &ConstantSolution::input_curvature, "G u")
        .def_readonly("time_interval", &ConstantSolution::time_interval, "The set over the step");
    // a step with a constant input
    py::class_<AffineSolution>(m, "AffineSolution", "The solution of a step with a constant input.")
        .def_readonly("time_point", &AffineSolution::time_point, "The set at the end")
        .def_readonly("constant", &AffineSolution::constant, "The part of the constant input")
        .def_readonly("time_interval", &AffineSolution::time_interval, "The set over the step")
        .def_readonly("state_curvature", &AffineSolution::state_curvature, "F X")
        .def_readonly("input_curvature", &AffineSolution::input_curvature, "G u");
    // one step of reach, and what it hands on
    py::class_<OneStep>(m, "OneStep", "One step of reach with the sets it is made of.")
        .def_readonly("time_point", &OneStep::time_point, "The reachable set at the end")
        .def_readonly("time_interval", &OneStep::time_interval, "The reachable set over the step")
        // the parts the sets of the step are made of
        .def_readonly("homogeneous_time_point", &OneStep::homogeneous_time_point,
                      "The homogeneous solution at the end plus the constant input")
        .def_readonly("homogeneous_time_interval", &OneStep::homogeneous_time_interval,
                      "The enclosure of the step without the time-varying input")
        // the input solutions and the curvatures
        .def_readonly("time_varying", &OneStep::time_varying, "The time-varying input solution")
        .def_readonly("constant", &OneStep::constant, "The constant input solution")
        .def_readonly("state_curvature", &OneStep::state_curvature, "F X")
        .def_readonly("input_curvature", &OneStep::input_curvature, "G u");
    // the error of a linearized trajectory
    py::class_<TrajectoryError>(m, "TrajectoryError", "The error of a linearized trajectory.")
        .def_readonly("error", &TrajectoryError::error, "The set that encloses the error")
        .def_readonly("c_tilde", &TrajectoryError::c_tilde,
                      "The box of the coefficients A_tilde' n")
        .def_readonly("d_tilde", &TrajectoryError::d_tilde, "The box of the offset -n' u_tilde");
    // what a step hands on to the next
    py::class_<ReachState>(m, "ReachState", "What a step of init_reach and post hands on.")
        .def_readonly("homogeneous", &ReachState::homogeneous, "The homogeneous set over the step")
        .def_readonly("homogeneous_time_point", &ReachState::homogeneous_time_point,
                      "The homogeneous set at the end")
        .def_readonly("aux", &ReachState::aux, "The input solution of the first step, mapped on")
        .def_readonly("par", &ReachState::par, "The sum of the input solutions so far")
        .def_readonly("trans", &ReachState::trans, "The constant part of the input");
    // one step of init_reach or post
    py::class_<ReachStep>(m, "ReachStep", "One step of init_reach or post.")
        .def_readonly("time_interval", &ReachStep::time_interval, "The reachable set over the step")
        .def_readonly("time_point", &ReachStep::time_point, "The reachable set at the end")
        .def_readonly("state", &ReachStep::state, "The state for the next step");
    return canonical;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_linear_sys(py::module_ &m) {
    // the results of the steps first, then the system
    py::class_<CanonicalForm> canonical = bind_linear_steps(m);
    py::class_<LinearSys>(m, "LinearSys", "The linear system x' = A x + B u, y = C x.")
        .def(py::init([](const Array &A, const py::object &B, const py::object &C,
                         bool custom_backward) {
                 // custom_backward: hand-written backward pass of the matrix exponential (torch)
                 const auto t = [&](const py::object &o, const char *what) {
#ifdef CORACPP_PYTHON_TORCH
                     if (custom_backward) return from_torch(py::cast<torch::Tensor>(o), true);
#endif
                     if (custom_backward)
                         CORA_FAIL(Error::install, "custom_backward needs the torch build");
                     return matrix_of(o, what);
                 };
                 if (B.is_none()) return LinearSys(t(A, "A"));
                 // the output matrix is optional
                 return LinearSys(t(A, "A"), t(B, "B"),
                                  C.is_none() ? std::nullopt : std::optional<Tensor>(t(C, "C")));
             }),
             py::arg("A"), py::arg("B") = py::none(), py::arg("C") = py::none(),
             py::arg("custom_backward") = false,
             "x' = A x (+ B u), y = C x: A (..., n, n), B (n, m), C (p, n); without C the output "
             "is x")
        .def_property_readonly(
            "A", [](const LinearSys &sys) { return matrix(sys.A()); },
            "The system matrix A (..., n, n)")
        .def_property_readonly(
            "B",
            [](const LinearSys &sys) -> std::optional<Array> {
                if (!sys.B()) return std::nullopt;
                return matrix(*sys.B());
            },
            "The input matrix B (n, m), or None")
        .def_property_readonly(
            "C",
            [](const LinearSys &sys) -> std::optional<Array> {
                // the output matrix is optional
                if (!sys.C()) return std::nullopt;
                return matrix(*sys.C());
            },
            "The output matrix C (p, n), or None (then the output is x)")
        .def_property_readonly("dim", &LinearSys::dim, "The number of states n")
        .def(
            "reach",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                const LinearSys &sys = py::cast<const LinearSys &>(self);
                return run_with_kwargs<ReachProblem<>, alg::LinearReach>(
                    self, "reach", args, kwargs, {},
                    [&](const ReachProblem<> &p, const alg::LinearReach &a) {
                        return py::cast(sys.reach(p, a));
                    },
                    [&](const ReachProblem<> &p) { sys.validate(p); });
            },
            "reach(initial_set=X0, t_final=T, alg='standard', time_step=dt, taylor_terms=10, "
            "zonotope_order=50, input_set=U): the reachable sets; alg 'standard' or "
            "'wrapping_free', or one registered with cora.register_algorithm")
        // output sets of the reachable sets
        .def("output_set", &LinearSys::output_set, py::arg("R"),
             "The output sets y = C x of the reachable sets R")
        .def(
            "simulate",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                const LinearSys &sys = py::cast<const LinearSys &>(self);
                return run_with_kwargs<SimulationProblem, alg::LinearSimulate>(
                    self, "simulate", args, kwargs, {},
                    [&](const SimulationProblem &p, const alg::LinearSimulate &a) {
                        return stack_time(sys.simulate(p, a), p.initial_state);
                    });
            },
            "simulate(initial_state=x0 (..., N, n), t_final=T, time_step=dt, input=u (N, m) or "
            "(m,)): the states (steps + 1, ..., N, n), time first; exact")
        // random trajectories from points of the sets
        .def(
            "simulate_random",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                const LinearSys &sys = py::cast<const LinearSys &>(self);
                const int64_t points =
                    py::cast<int64_t>(required(kwargs, "points", "simulate_random"));
                // random simulation needs the points and the generator
                cora::Rng &rng = py::cast<cora::Rng &>(required(kwargs, "rng", "simulate_random"));
                return run_with_kwargs<RandomSimulationProblem, alg::LinearSimulate>(
                    self, "simulate_random", args, kwargs, {"points", "rng"},
                    [&](const RandomSimulationProblem &p, const alg::LinearSimulate &a) {
                        return stack_time(sys.simulate_random(p, a, points, rng));
                    });
            },
            "simulate_random(initial_set=X0, t_final=T, time_step=dt, points=N, rng=rng, "
            "input_set=U): simulate from N random points of X0 (and constant inputs of U)")
        // the matrices of one step
        .def("correction_matrix_state", &LinearSys::correction_matrix_state, py::arg("time_step"),
             py::arg("taylor_terms"), "The interval matrix F of the curvature enlargement")
        .def("correction_matrix_input", &LinearSys::correction_matrix_input, py::arg("time_step"),
             py::arg("taylor_terms"), "The interval matrix G of the curvature of the input")
        .def("expm_remainder", &LinearSys::expm_remainder, py::arg("time_step"),
             py::arg("taylor_terms"), "The error box of the truncated series of e^{|A| dt}")
        // canonical form, with the constant input per step
        .def(
            "canonical_form",
            [](const LinearSys &sys, const Zonotope &U, const py::object &u_vec) {
                return sys.canonical_form(
                    U, u_vec.is_none() ? std::nullopt
                                       : std::optional<Tensor>(matrix_of(u_vec, "u_vec")));
            },
            py::arg("U"), py::arg("u_vec") = py::none(),
            "The system with B = I, the centered input set and the constant input per step")
        // canonical form
        .def("is_canonical_form", &LinearSys::is_canonical_form,
             "Whether B and C are identity matrices")
        // the solutions of one step
        .def("homogeneous_solution", &LinearSys::homogeneous_solution, py::arg("X"),
             py::arg("time_step"), py::arg("taylor_terms"),
             "The solution of x' = A x over one step: the set at its end, over it and F X")
        // the input solutions: the terms apart, and for a constant input
        .def("particular_solution_time_varying", &LinearSys::particular_solution_time_varying,
             py::arg("U"), py::arg("time_step"), py::arg("taylor_terms"),
             "What the input u(t) in U adds over one step, the terms of A kept apart")
        .def("particular_solution_constant", &LinearSys::particular_solution_constant, py::arg("U"),
             py::arg("time_step"), py::arg("taylor_terms"),
             "What a constant input in U adds over one step, with its curvature")
        // the solution with a constant input u
        .def(
            "affine_solution",
            [](const LinearSys &sys, const Zonotope &X, const py::object &u, double time_step,
               int taylor_terms) {
                return sys.affine_solution(X, point_of(u, "u"), time_step, taylor_terms);
            },
            py::arg("X"), py::arg("u"), py::arg("time_step"), py::arg("taylor_terms"),
            "The solution of one step of x' = A x + u for the constant input u (n,)")
        // a whole step of reach
        .def(
            "one_step",
            [](const LinearSys &sys, const Zonotope &X, const Zonotope &U, const py::object &u,
               double time_step, int taylor_terms) {
                return sys.one_step(X, U, point_of(u, "u"), time_step, taylor_terms);
            },
            py::arg("X"), py::arg("U"), py::arg("u"), py::arg("time_step"), py::arg("taylor_terms"),
            "One step of reach from X with the input set U and the constant input u (n,)")
        // the first step and the steps after it
        .def(
            "init_reach",
            [](const LinearSys &sys, const Zonotope &R_init, const std::optional<Zonotope> &U,
               const py::object &u_trans, const std::string &alg, const py::kwargs &kwargs) {
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                return sys.init_reach(R_init, U,
                                      u_trans.is_none()
                                          ? std::nullopt
                                          : std::optional<Tensor>(point_of(u_trans, "u_trans")),
                                      linear_reach_algorithm(alg, options, "init_reach"));
            },
            py::arg("R_init"), py::arg("U") = py::none(), py::arg("u_trans") = py::none(),
            py::arg("alg") = "standard",
            "The first step of the algorithm 'standard' or 'wrapping_free' (options as keywords)")
        // the steps after the first
        .def(
            "post",
            [](const LinearSys &sys, const ReachState &state, const std::string &alg,
               const py::kwargs &kwargs) {
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                return sys.post(state, linear_reach_algorithm(alg, options, "post"));
            },
            py::arg("state"), py::arg("alg") = "standard",
            "The step after state, with the algorithm and options of init_reach")
        // the adaptive error of the input solution
        .def(
            "error_solution_adaptive",
            [](const LinearSys &sys, const Zonotope &Vdyn, double time_step, double zeta_tabs,
               const std::optional<Zonotope> &Vstat, const std::optional<int> &taylor_terms) {
                return sys.error_solution_adaptive(Vdyn, Vstat, time_step, zeta_tabs, taylor_terms);
            },
            py::arg("Vdyn"), py::arg("time_step"), py::arg("zeta_tabs"),
            py::arg("Vstat") = py::none(), py::arg("taylor_terms") = py::none(),
            "The error of the input solution over a step, cut where the series gains little")
        // the error of the linearization
        .def(
            "trajectory_error",
            [](const LinearSys &sys, const py::object &f, const py::object &u, const Zonotope &R0,
               double t_min, double t_max, double t_c, int order, const py::object &n) {
                // one flow value, or the values at the start and the end
                std::vector<Tensor> flows;
                if (py::isinstance<py::list>(f) || py::isinstance<py::tuple>(f))
                    for (const py::handle &x : f) flows.push_back(point_of(x, "f"));
                else
                    flows.push_back(point_of(f, "f"));
                return sys.trajectory_error(flows, point_of(u, "u"), R0, t_min, t_max, t_c, order,
                                            point_of(n, "n"));
            },
            py::arg("f"), py::arg("u"), py::arg("R0"), py::arg("t_min"), py::arg("t_max"),
            py::arg("t_c"), py::arg("order"), py::arg("n"),
            "The error of the trajectories against the linearization around t_c, as a set and two "
            "boxes")
        // equality, text and random systems
        .def("isequal", &LinearSys::isequal, py::arg("other"), py::arg("tol") = py::none(),
             "Whether the matrices agree up to tol (default: the repository tolerance)")
        // equal systems have equal matrices
        .def("__eq__",
             [](const LinearSys &a, const py::object &b) -> py::object {
                 if (!py::isinstance<LinearSys>(b)) return not_implemented();
                 return py::cast(a == b.cast<const LinearSys &>());
             })
        .def("__ne__",
             [](const LinearSys &a, const py::object &b) -> py::object {
                 if (!py::isinstance<LinearSys>(b)) return not_implemented();
                 return py::cast(a != b.cast<const LinearSys &>());
             })
        .def("__repr__", &LinearSys::display)
        .def("__str__", &LinearSys::display)
        // a random stable system
        .def_static("generate_random", &LinearSys::generate_random, py::arg("rng"),
                    py::arg("state_dimension") = py::none(),
                    py::arg("input_dimension") = py::none(),
                    py::arg("output_dimension") = py::none(), py::arg("real_interval") = py::none(),
                    py::arg("imaginary_interval") = py::none(),
                    "A random system with stable eigenvalues in a box of the complex plane")
        // the system as a nonlinear one
        .def("nonlinear_sys", &LinearSys::nonlinear_sys,
             "The system x' = A x as a NonlinearSys (without inputs)")
        // sampling and identification
        .def("linear_sys_dt", &LinearSys::linear_sys_dt, py::arg("time_step"),
             "The system sampled with time_step, the input held over a step: a LinearSysDT")
        .def_static(
            "identify",
            [](const Trajectory &trajectories, const std::string &alg, const py::kwargs &kwargs) {
                // the options of the algorithm are the keywords
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                const LinearFit fit = LinearSys::identify(
                    trajectories, step_algorithm<alg::LinearIdentify>(alg, options, "identify"));
                return py::make_tuple(fit.sys, values(fit.c));
            },
            py::arg("trajectories"), py::arg("alg") = "dmd",
            "identify(trajectories, alg='dmd' or 'opt', max_iterations=100): the fit (sys, c) of "
            "x' = A x + B u + c")
        .def("validate", &LinearSys::validate, py::arg("problem"),
             "The checks of a reach problem against the system")
        .def(
            "verify",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                // verify needs the specifications
                const LinearSys &sys = py::cast<const LinearSys &>(self);
                const std::vector<Specification> specs =
                    py::cast<std::vector<Specification>>(required(kwargs, "specs", "verify"));
                return run_with_kwargs<ReachProblem<>, alg::LinearVerify>(
                    self, "verify", args, kwargs, {"specs"},
                    [&](const ReachProblem<> &p, const alg::LinearVerify &a) {
                        return py::cast(sys.verify(p, specs, a));
                    });
            },
            "verify(initial_set=R0, input_set=U, t_final=T, specs=[...], "
            "alg='reach_avoid_support_function', 'reach_avoid_zonotope' or 'reach_avoid_krylov'): "
            "whether every "
            "specification holds for the outputs up to t_final");
    // a canonical form holds a system, bound just now
    canonical.def_readonly("sys", &CanonicalForm::sys, "The system with B = I");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
