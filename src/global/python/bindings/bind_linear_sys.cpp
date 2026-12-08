// bind_linear_sys - the Python binding of linear sys
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/linear_identify.h"
#include "cora/cont_dynamics/algorithms/linear_reach.h"
#include "cora/cont_dynamics/algorithms/linear_simulate.h"
#include "cora/cont_dynamics/algorithms/linear_verify.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#ifdef CORACPP_PYTHON_TORCH // NOLINT(backend): from_torch is declared by the torch backend
#include "cora/global/backend/torch.h"
#endif

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;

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
    py::class_<HomogeneousSolution>(m, "HomogeneousSolution", docs::HomogeneousSolution)
        .def_readonly("time_point", &HomogeneousSolution::time_point,
                      docs::HomogeneousSolution_time_point)
        .def_readonly("time_interval", &HomogeneousSolution::time_interval,
                      docs::HomogeneousSolution_time_interval)
        .def_readonly("state_curvature", &HomogeneousSolution::state_curvature,
                      docs::HomogeneousSolution_state_curvature);
    // the solutions of a step
    py::class_<ConstantSolution>(m, "ConstantSolution", docs::ConstantSolution)
        .def_readonly("time_point", &ConstantSolution::time_point,
                      docs::ConstantSolution_time_point)
        .def_readonly("input_curvature", &ConstantSolution::input_curvature,
                      docs::ConstantSolution_input_curvature)
        .def_readonly("time_interval", &ConstantSolution::time_interval,
                      docs::ConstantSolution_time_interval);
    // a step with a constant input
    py::class_<AffineSolution>(m, "AffineSolution", docs::AffineSolution)
        .def_readonly("time_point", &AffineSolution::time_point, docs::AffineSolution_time_point)
        .def_readonly("constant", &AffineSolution::constant, docs::AffineSolution_constant)
        .def_readonly("time_interval", &AffineSolution::time_interval,
                      docs::AffineSolution_time_interval)
        .def_readonly("state_curvature", &AffineSolution::state_curvature,
                      docs::AffineSolution_state_curvature)
        .def_readonly("input_curvature", &AffineSolution::input_curvature,
                      docs::AffineSolution_input_curvature);
    // one step of reach, and what it hands on
    py::class_<OneStep>(m, "OneStep", docs::OneStep)
        .def_readonly("time_point", &OneStep::time_point, docs::OneStep_time_point)
        .def_readonly("time_interval", &OneStep::time_interval, docs::OneStep_time_interval)
        // the parts the sets of the step are made of
        .def_readonly("homogeneous_time_point", &OneStep::homogeneous_time_point,
                      docs::OneStep_homogeneous_time_point)
        .def_readonly("homogeneous_time_interval", &OneStep::homogeneous_time_interval,
                      docs::OneStep_homogeneous_time_interval)
        // the input solutions and the curvatures
        .def_readonly("time_varying", &OneStep::time_varying, docs::OneStep_time_varying)
        .def_readonly("constant", &OneStep::constant, docs::OneStep_constant)
        .def_readonly("state_curvature", &OneStep::state_curvature, docs::OneStep_state_curvature)
        .def_readonly("input_curvature", &OneStep::input_curvature, docs::OneStep_input_curvature);
    // the error of a linearized trajectory
    py::class_<TrajectoryError>(m, "TrajectoryError", docs::TrajectoryError)
        .def_readonly("error", &TrajectoryError::error, docs::TrajectoryError_error)
        .def_readonly("c_tilde", &TrajectoryError::c_tilde, docs::TrajectoryError_c_tilde)
        .def_readonly("d_tilde", &TrajectoryError::d_tilde, docs::TrajectoryError_d_tilde);
    // what a step hands on to the next
    py::class_<ReachState>(m, "ReachState", docs::ReachState)
        .def_readonly("homogeneous", &ReachState::homogeneous, docs::ReachState_homogeneous)
        .def_readonly("homogeneous_time_point", &ReachState::homogeneous_time_point,
                      docs::ReachState_homogeneous_time_point)
        .def_readonly("aux", &ReachState::aux, docs::ReachState_aux)
        .def_readonly("par", &ReachState::par, docs::ReachState_par)
        .def_readonly("trans", &ReachState::trans, docs::ReachState_trans);
    // one step of init_reach or post
    py::class_<ReachStep>(m, "ReachStep", docs::ReachStep)
        .def_readonly("time_interval", &ReachStep::time_interval, docs::ReachStep_time_interval)
        .def_readonly("time_point", &ReachStep::time_point, docs::ReachStep_time_point)
        .def_readonly("state", &ReachStep::state, docs::ReachStep_state);
    return canonical;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_linear_sys(py::module_ &m) {
    // the results of the steps first, then the system
    py::class_<CanonicalForm> canonical = bind_linear_steps(m);
    py::class_<LinearSys>(m, "LinearSys", docs::LinearSys)
        .def(py::init([](const Array &A, const py::object &B, const py::object &C,
                         bool custom_backward) {
                 // custom_backward: hand-written backward pass of the matrix exponential (torch)
                 const auto t = [&](const py::object &o, const char *what) {
#ifdef CORACPP_PYTHON_TORCH
                     if (custom_backward)
                         return from_torch(py::cast<torch::Tensor>(o), true);
#endif
                     if (custom_backward)
                         CORA_FAIL(Error::install, "custom_backward needs the torch build");
                     return matrix_of(o, what);
                 };
                 if (B.is_none())
                     return LinearSys(t(A, "A"));
                 // the output matrix is optional
                 return LinearSys(t(A, "A"), t(B, "B"),
                                  C.is_none() ? std::nullopt : std::optional<Tensor>(t(C, "C")));
             }),
             py::arg("A"), py::arg("B") = py::none(), py::arg("C") = py::none(),
             py::arg("custom_backward") = false, docs::LinearSys_LinearSys)
        .def_property_readonly(
            "A", [](const LinearSys &sys) { return matrix(sys.A()); }, docs::LinearSys_A)
        .def_property_readonly(
            "B",
            [](const LinearSys &sys) -> std::optional<Array> {
                if (!sys.B())
                    return std::nullopt;
                return matrix(*sys.B());
            },
            docs::LinearSys_B)
        .def_property_readonly(
            "C",
            [](const LinearSys &sys) -> std::optional<Array> {
                // the output matrix is optional
                if (!sys.C())
                    return std::nullopt;
                return matrix(*sys.C());
            },
            docs::LinearSys_C)
        .def_property_readonly("dim", &LinearSys::dim, docs::LinearSys_dim)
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
            docs::LinearSys_reach)
        // output sets of the reachable sets
        .def("output_set", &LinearSys::output_set, py::arg("R"), docs::LinearSys_output_set)
        .def(
            "simulate",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                const LinearSys &sys = py::cast<const LinearSys &>(self);
                return run_with_kwargs<SimulationProblem, alg::LinearSimulate>(
                    self, "simulate", args, kwargs, {},
                    [&](const SimulationProblem &p, const alg::LinearSimulate &a) {
                        return py::cast(sys.simulate(p, a));
                    });
            },
            docs::LinearSys_simulate)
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
                        return py::cast(sys.simulate_random(p, a, points, rng));
                    });
            },
            docs::LinearSys_simulate_random)
        // the matrices of one step
        .def("correction_matrix_state", &LinearSys::correction_matrix_state, py::arg("time_step"),
             py::arg("taylor_terms"), docs::LinearSys_correction_matrix_state)
        .def("correction_matrix_input", &LinearSys::correction_matrix_input, py::arg("time_step"),
             py::arg("taylor_terms"), docs::LinearSys_correction_matrix_input)
        .def("expm_remainder", &LinearSys::expm_remainder, py::arg("time_step"),
             py::arg("taylor_terms"), docs::LinearSys_expm_remainder)
        // canonical form, with the constant input per step
        .def(
            "canonical_form",
            [](const LinearSys &sys, const Zonotope &U, const py::object &u_vec) {
                return sys.canonical_form(
                    U, u_vec.is_none() ? std::nullopt
                                       : std::optional<Tensor>(matrix_of(u_vec, "u_vec")));
            },
            py::arg("U"), py::arg("u_vec") = py::none(), docs::LinearSys_canonical_form)
        // canonical form
        .def("is_canonical_form", &LinearSys::is_canonical_form, docs::LinearSys_is_canonical_form)
        // the solutions of one step
        .def("homogeneous_solution", &LinearSys::homogeneous_solution, py::arg("X"),
             py::arg("time_step"), py::arg("taylor_terms"), docs::LinearSys_homogeneous_solution)
        // the input solutions: the terms apart, and for a constant input
        .def("particular_solution_time_varying", &LinearSys::particular_solution_time_varying,
             py::arg("U"), py::arg("time_step"), py::arg("taylor_terms"),
             docs::LinearSys_particular_solution_time_varying)
        .def("particular_solution_constant", &LinearSys::particular_solution_constant, py::arg("U"),
             py::arg("time_step"), py::arg("taylor_terms"),
             docs::LinearSys_particular_solution_constant)
        // the solution with a constant input u
        .def(
            "affine_solution",
            [](const LinearSys &sys, const Zonotope &X, const py::object &u, double time_step,
               int taylor_terms) {
                return sys.affine_solution(X, point_of(u, "u"), time_step, taylor_terms);
            },
            py::arg("X"), py::arg("u"), py::arg("time_step"), py::arg("taylor_terms"),
            docs::LinearSys_affine_solution)
        // a whole step of reach
        .def(
            "one_step",
            [](const LinearSys &sys, const Zonotope &X, const Zonotope &U, const py::object &u,
               double time_step, int taylor_terms) {
                return sys.one_step(X, U, point_of(u, "u"), time_step, taylor_terms);
            },
            py::arg("X"), py::arg("U"), py::arg("u"), py::arg("time_step"), py::arg("taylor_terms"),
            docs::LinearSys_one_step)
        // the first step and the steps after it
        .def(
            "init_reach",
            [](const LinearSys &sys, const Zonotope &R_init, const std::optional<Zonotope> &U,
               const py::object &u_trans, const std::string &alg, const py::kwargs &kwargs) {
                py::dict options;
                for (const auto &item : kwargs)
                    options[item.first] = item.second;
                return sys.init_reach(R_init, U,
                                      u_trans.is_none()
                                          ? std::nullopt
                                          : std::optional<Tensor>(point_of(u_trans, "u_trans")),
                                      linear_reach_algorithm(alg, options, "init_reach"));
            },
            py::arg("R_init"), py::arg("U") = py::none(), py::arg("u_trans") = py::none(),
            py::arg("alg") = "standard", docs::LinearSys_init_reach)
        // the steps after the first
        .def(
            "post",
            [](const LinearSys &sys, const ReachState &state, const std::string &alg,
               const py::kwargs &kwargs) {
                py::dict options;
                for (const auto &item : kwargs)
                    options[item.first] = item.second;
                return sys.post(state, linear_reach_algorithm(alg, options, "post"));
            },
            py::arg("state"), py::arg("alg") = "standard", docs::LinearSys_post)
        // the adaptive error of the input solution
        .def(
            "error_solution_adaptive",
            [](const LinearSys &sys, const Zonotope &Vdyn, double time_step, double zeta_tabs,
               const std::optional<Zonotope> &Vstat, const std::optional<int> &taylor_terms) {
                return sys.error_solution_adaptive(Vdyn, Vstat, time_step, zeta_tabs, taylor_terms);
            },
            py::arg("Vdyn"), py::arg("time_step"), py::arg("zeta_tabs"),
            py::arg("Vstat") = py::none(), py::arg("taylor_terms") = py::none(),
            docs::LinearSys_error_solution_adaptive)
        // the error of the linearization
        .def(
            "trajectory_error",
            [](const LinearSys &sys, const py::object &f, const py::object &u, const Zonotope &R0,
               double t_min, double t_max, double t_c, int order, const py::object &n) {
                // one flow value, or the values at the start and the end
                std::vector<Tensor> flows;
                if (py::isinstance<py::list>(f) || py::isinstance<py::tuple>(f))
                    for (const py::handle &x : f)
                        flows.push_back(point_of(x, "f"));
                else
                    flows.push_back(point_of(f, "f"));
                return sys.trajectory_error(flows, point_of(u, "u"), R0, t_min, t_max, t_c, order,
                                            point_of(n, "n"));
            },
            py::arg("f"), py::arg("u"), py::arg("R0"), py::arg("t_min"), py::arg("t_max"),
            py::arg("t_c"), py::arg("order"), py::arg("n"), docs::LinearSys_trajectory_error)
        // equality, text and random systems
        .def("isequal", &LinearSys::isequal, py::arg("other"), py::arg("tol") = py::none(),
             docs::LinearSys_isequal)
        // equal systems have equal matrices
        .def("__eq__",
             [](const LinearSys &a, const py::object &b) -> py::object {
                 if (!py::isinstance<LinearSys>(b))
                     return not_implemented();
                 return py::cast(a == b.cast<const LinearSys &>());
             })
        .def("__ne__",
             [](const LinearSys &a, const py::object &b) -> py::object {
                 if (!py::isinstance<LinearSys>(b))
                     return not_implemented();
                 return py::cast(a != b.cast<const LinearSys &>());
             })
        .def("__repr__", &LinearSys::display)
        .def("__str__", &LinearSys::display)
        // a random stable system
        .def_static("generate_random", &LinearSys::generate_random, py::arg("rng"),
                    py::arg("state_dimension") = py::none(),
                    py::arg("input_dimension") = py::none(),
                    py::arg("output_dimension") = py::none(), py::arg("real_interval") = py::none(),
                    py::arg("imaginary_interval") = py::none(), docs::LinearSys_generate_random)
        // the system as a nonlinear one
        .def("nonlinear_sys", &LinearSys::nonlinear_sys, docs::LinearSys_nonlinear_sys)
        // sampling and identification
        .def("linear_sys_dt", &LinearSys::linear_sys_dt, py::arg("time_step"),
             docs::LinearSys_linear_sys_dt)
        .def_static(
            "identify",
            [](const Trajectory &trajectories, const std::string &alg, const py::kwargs &kwargs) {
                // the options of the algorithm are the keywords
                py::dict options;
                for (const auto &item : kwargs)
                    options[item.first] = item.second;
                const LinearFit fit = LinearSys::identify(
                    trajectories, step_algorithm<alg::LinearIdentify>(alg, options, "identify"));
                return py::make_tuple(fit.sys, values(fit.c));
            },
            py::arg("trajectories"), py::arg("alg") = "dmd", docs::LinearSys_identify)
        .def("validate", &LinearSys::validate, py::arg("problem"), docs::LinearSys_validate)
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
            docs::LinearSys_verify);
    // a canonical form holds a system, bound just now
    canonical.def_readonly("sys", &CanonicalForm::sys, "The system with B = I");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
