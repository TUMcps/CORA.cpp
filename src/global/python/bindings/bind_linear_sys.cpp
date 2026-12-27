// bind_linear_sys - the Python binding of linear sys
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/linear_identify.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/linear_backward.h"
#include "cora/dynamics/linear_sys/algorithms/linear_reach.h"
#include "cora/dynamics/linear_sys/algorithms/linear_simulate.h"
#include "cora/dynamics/linear_sys/algorithms/linear_verify.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/backward_problem.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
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
alg::LinearReach linear_reach_algorithm(const std::string &name, py::dict kwargs) {
    return step_algorithm<alg::LinearReach>(name, std::move(kwargs));
}

/// The result structs of the steps of a linear system, with their sets as properties.
py::class_<CanonicalForm> bind_linear_steps(py::module_ &m) {
    // CanonicalForm -------------------------------------------------------------------------------

    py::class_<CanonicalForm> canonical(m, "CanonicalForm",
                                        "A system in canonical form with its input.");
    canonical.def_readonly("U", &CanonicalForm::U, docs::CanonicalForm_U)
        .def_property_readonly(
            "u", [](const CanonicalForm &c) { return matrix(c.u); }, docs::CanonicalForm_u)
        .def_readonly("V", &CanonicalForm::V, docs::CanonicalForm_V)
        .def_property_readonly(
            "v", [](const CanonicalForm &c) { return optional_values(c.v); },
            docs::CanonicalForm_v);


    // HomogeneousSolution -------------------------------------------------------------------------

    py::class_<HomogeneousSolution>(m, "HomogeneousSolution", docs::HomogeneousSolution)
        .def_readonly("time_point", &HomogeneousSolution::time_point,
                      docs::HomogeneousSolution_time_point)
        .def_readonly("time_interval", &HomogeneousSolution::time_interval,
                      docs::HomogeneousSolution_time_interval)
        .def_readonly("state_curvature", &HomogeneousSolution::state_curvature,
                      docs::HomogeneousSolution_state_curvature);


    // ConstantSolution ----------------------------------------------------------------------------

    py::class_<ConstantSolution>(m, "ConstantSolution", docs::ConstantSolution)
        .def_readonly("time_point", &ConstantSolution::time_point,
                      docs::ConstantSolution_time_point)
        .def_readonly("input_curvature", &ConstantSolution::input_curvature,
                      docs::ConstantSolution_input_curvature)
        .def_readonly("time_interval", &ConstantSolution::time_interval,
                      docs::ConstantSolution_time_interval);


    // AffineSolution ------------------------------------------------------------------------------

    py::class_<AffineSolution>(m, "AffineSolution", docs::AffineSolution)
        .def_readonly("time_point", &AffineSolution::time_point, docs::AffineSolution_time_point)
        .def_readonly("constant", &AffineSolution::constant, docs::AffineSolution_constant)
        .def_readonly("time_interval", &AffineSolution::time_interval,
                      docs::AffineSolution_time_interval)
        .def_readonly("state_curvature", &AffineSolution::state_curvature,
                      docs::AffineSolution_state_curvature)
        .def_readonly("input_curvature", &AffineSolution::input_curvature,
                      docs::AffineSolution_input_curvature);


    // OneStep -------------------------------------------------------------------------------------

    py::class_<OneStep>(m, "OneStep", docs::OneStep)
        .def_readonly("time_point", &OneStep::time_point, docs::OneStep_time_point)
        .def_readonly("time_interval", &OneStep::time_interval, docs::OneStep_time_interval)
        .def_readonly("homogeneous_time_point", &OneStep::homogeneous_time_point,
                      docs::OneStep_homogeneous_time_point)
        .def_readonly("homogeneous_time_interval", &OneStep::homogeneous_time_interval,
                      docs::OneStep_homogeneous_time_interval)
        .def_readonly("time_varying", &OneStep::time_varying, docs::OneStep_time_varying)
        .def_readonly("constant", &OneStep::constant, docs::OneStep_constant)
        .def_readonly("state_curvature", &OneStep::state_curvature, docs::OneStep_state_curvature)
        .def_readonly("input_curvature", &OneStep::input_curvature, docs::OneStep_input_curvature);


    // TrajectoryError -----------------------------------------------------------------------------

    py::class_<TrajectoryError>(m, "TrajectoryError", docs::TrajectoryError)
        .def_readonly("error", &TrajectoryError::error, docs::TrajectoryError_error)
        .def_readonly("c_tilde", &TrajectoryError::c_tilde, docs::TrajectoryError_c_tilde)
        .def_readonly("d_tilde", &TrajectoryError::d_tilde, docs::TrajectoryError_d_tilde);


    // ReachState ----------------------------------------------------------------------------------

    py::class_<ReachState>(m, "ReachState", docs::ReachState)
        .def_readonly("homogeneous", &ReachState::homogeneous, docs::ReachState_homogeneous)
        .def_readonly("homogeneous_time_point", &ReachState::homogeneous_time_point,
                      docs::ReachState_homogeneous_time_point)
        .def_readonly("aux", &ReachState::aux, docs::ReachState_aux)
        .def_readonly("par", &ReachState::par, docs::ReachState_par)
        .def_readonly("trans", &ReachState::trans, docs::ReachState_trans);


    // ReachStep -----------------------------------------------------------------------------------

    py::class_<ReachStep>(m, "ReachStep", docs::ReachStep)
        .def_readonly("time_interval", &ReachStep::time_interval, docs::ReachStep_time_interval)
        .def_readonly("time_point", &ReachStep::time_point, docs::ReachStep_time_point)
        .def_readonly("state", &ReachStep::state, docs::ReachStep_state);
    return canonical;
}

/// A LinearSys from Python arguments.
auto aux_from_matrices(const Array &A, const py::object &B, const py::object &C,
                       bool custom_backward, const py::object &c, const py::object &D,
                       const py::object &k, const py::object &E, const py::object &F) {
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
    // every term is optional; an offset is a vector
    const auto term = [&](const py::object &o, const char *what) {
        return o.is_none() ? std::nullopt : std::optional<Tensor>(t(o, what));
    };
    return LinearSys(t(A, "A"), term(B, "B"), optional_array(c, "c"), term(C, "C"), term(D, "D"),
                     optional_array(k, "k"), term(E, "E"), term(F, "F"));
}

/// The property of an optional matrix or offset of a LinearSys.
template <const std::optional<Tensor> &(LinearSys::*Term)() const noexcept>
py::object aux_term(const LinearSys &sys) {
    return optional_values((sys.*Term)());
}

/// LinearSys `__eq__` for Python.
py::object aux_eq(const LinearSys &a, const py::object &b) {
    if (!py::isinstance<LinearSys>(b)) {
        return not_implemented();
    }
    return py::cast(a == b.cast<const LinearSys &>());
}

/// LinearSys `__ne__` for Python.
py::object aux_ne(const LinearSys &a, const py::object &b) {
    if (!py::isinstance<LinearSys>(b)) {
        return not_implemented();
    }
    return py::cast(a != b.cast<const LinearSys &>());
}

/// LinearSys `simulate` for Python.
auto aux_simulate(const py::object &self, const py::args &args, const py::kwargs &kwargs) {
    const LinearSys &sys = py::cast<const LinearSys &>(self);
    return run_with_kwargs<SimulationProblem, alg::LinearSimulate>(
        self, "simulate", args, kwargs, {},
        [&](const SimulationProblem &p, const alg::LinearSimulate &a) {
            return py::cast(sys.simulate(p, a));
        });
}

/// LinearSys `simulate_random` for Python.
auto aux_simulate_random(const py::object &self, const py::args &args, const py::kwargs &kwargs) {
    // random simulations from points of the sets of the problem of reach
    const LinearSys &sys = py::cast<const LinearSys &>(self);
    return run_simulate_random<alg::LinearSimulateRandom>(
        self, args, kwargs,
        [&](const ReachProblem<Set> &p, const alg::LinearSimulateRandom &a, int64_t num_samples,
            cora::Rng *rng) {
            return py::cast(rng ? sys.simulate_random(p, a, num_samples, *rng)
                                : sys.simulate_random(p, a, num_samples));
        });
}

/// LinearSys `affine_solution` for Python.
auto aux_affine_solution(const LinearSys &sys, const Zonotope &X, const py::object &u,
                         double time_step, int taylor_terms) {
    return sys.affine_solution(X, point_of(u, "u"), time_step, taylor_terms);
}

/// LinearSys `canonical_form` for Python.
auto aux_canonical_form(const LinearSys &sys, const Zonotope &U, const py::object &u_vec,
                        const std::optional<Zonotope> &W, const std::optional<Zonotope> &V,
                        const py::object &v_vec) {
    return sys.canonical_form(U, optional_array(u_vec, "u_vec"), W, V,
                              optional_array(v_vec, "v_vec"));
}

/// LinearSys `output_set` for Python.
auto aux_output_set(const LinearSys &sys, const ReachSet<> &R,
                    const std::optional<Zonotope> &input_set,
                    const std::optional<Zonotope> &noise_set) {
    // without the sets a system with D or F refuses
    return !input_set && !noise_set
               ? sys.output_set(R)
               : sys.output_set(R, {.input_set = input_set, .noise_set = noise_set});
}

/// LinearSys `error_solution_adaptive` for Python.
auto aux_error_solution_adaptive(const LinearSys &sys, const Zonotope &Vdyn, double time_step,
                                 double zeta_tabs, const std::optional<Zonotope> &Vstat,
                                 const std::optional<int> &taylor_terms) {
    return sys.error_solution_adaptive(Vdyn, Vstat, time_step, zeta_tabs, taylor_terms);
}

/// LinearSys `init_reach` for Python.
auto aux_init_reach(const LinearSys &sys, const Zonotope &R_init, const std::optional<Zonotope> &U,
                    const py::object &u_trans, const std::string &alg, const py::kwargs &kwargs) {
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    return sys.init_reach(R_init, U,
                          u_trans.is_none() ? std::nullopt
                                            : std::optional<Tensor>(point_of(u_trans, "u_trans")),
                          linear_reach_algorithm(alg, options));
}

/// LinearSys `one_step` for Python.
auto aux_one_step(const LinearSys &sys, const Zonotope &X, const Zonotope &U, const py::object &u,
                  double time_step, int taylor_terms) {
    return sys.one_step(X, U, point_of(u, "u"), time_step, taylor_terms);
}

/// LinearSys `post` for Python.
auto aux_post(const LinearSys &sys, const ReachState &state, const std::string &alg,
              const py::kwargs &kwargs) {
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    return sys.post(state, linear_reach_algorithm(alg, options));
}

/// LinearSys `reach` for Python: the set stays in the class of the initial set.
auto aux_reach(const py::object &self, const py::args &args, const py::kwargs &kwargs) {
    const LinearSys &sys = py::cast<const LinearSys &>(self);
    return run_reach_by_set<alg::StandardOperations, alg::ZonotopeLinearReach,
                            alg::PolyLinearReach>(
        self, "its steps", args, kwargs,
        [&](const auto &p, const auto &a) { return py::cast(sys.reach(p, a)); },
        [&](const auto &p) { sys.validate(p); });
}

/// LinearSys `trajectory_error` for Python.
auto aux_trajectory_error(const LinearSys &sys, const py::object &f, const py::object &u,
                          const Zonotope &R0, double t_min, double t_max, double t_c, int order,
                          const py::object &n) {
    // one flow value, or the values at the start and the end
    std::vector<Tensor> flows;
    if (py::isinstance<py::list>(f) || py::isinstance<py::tuple>(f)) {
        for (const py::handle &x : f) {
            flows.push_back(point_of(x, "f"));
        }
    } else {
        flows.push_back(point_of(f, "f"));
    }
    return sys.trajectory_error(flows, point_of(u, "u"), R0, t_min, t_max, t_c, order,
                                point_of(n, "n"));
}

/// LinearSys `reach_backward` for Python: the algorithm by name, with its options as keywords, or
/// as an object of cora.dynamics.alg.
auto aux_reach_backward(const LinearSys &sys, const Polytope &target_set, double t_final,
                        const py::object &input_set, const py::object &disturbance_set,
                        const py::object &alg, const py::kwargs &kwargs) {
    // 1. the problem
    BackwardProblem problem{.target_set = target_set, .t_final = t_final};
    if (!input_set.is_none()) {
        problem.input_set = py::cast<Zonotope>(input_set);
    }
    if (!disturbance_set.is_none()) {
        problem.disturbance_set = py::cast<Zonotope>(disturbance_set);
    }
    // 2. an object of cora.dynamics.alg takes no keyword; a name takes its options as keywords
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    if (!alg.is_none() && !py::isinstance<py::str>(alg)) {
        const std::optional<alg::LinearBackward> chosen =
            variant_of_object<alg::LinearBackward>(alg);
        if (!chosen) {
            CORA_FAIL(Error::wrong_value, std::string(py::str(py::repr(alg))) +
                                              " is no algorithm of LinearSys.reach_backward");
        }
        refuse_leftovers(options, {"target_set", "t_final", "input_set", "disturbance_set"});
        return py::cast(sys.reach_backward(problem, *chosen));
    }
    const std::string name = alg.is_none() ? "backward_ae" : py::cast<std::string>(alg);
    return py::cast(
        sys.reach_backward(problem, step_algorithm<alg::LinearBackward>(name, std::move(options))));
}

/// LinearSys `verify` for Python.
auto aux_verify(const py::object &self, const py::args &args, const py::kwargs &kwargs) {
    // verify needs the specifications
    const LinearSys &sys = py::cast<const LinearSys &>(self);
    const std::vector<Specification> specs =
        py::cast<std::vector<Specification>>(required(kwargs, "specs"));
    return run_with_kwargs<ReachProblem<>, alg::LinearVerify>(
        self, "verify", args, kwargs, {"specs"},
        [&](const ReachProblem<> &p, const alg::LinearVerify &a) {
            return py::cast(sys.verify(p, specs, a));
        });
}

/// LinearSys `falsify` for Python.
auto aux_falsify(const LinearSys &sys, const std::vector<Specification> &specs,
                 const py::object &initial_set, double t_final, const py::object &input_set,
                 double t_start, const py::object &input, const std::string &algorithm,
                 double max_time, std::optional<int64_t> n_const_inp) {
    FalsifyProblem problem;
    problem.initial_set = set_of(initial_set);
    if (!input_set.is_none()) {
        problem.input_set = set_of(input_set);
    }
    problem.t_start = t_start;
    problem.t_final = t_final;
    if (!input.is_none()) {
        problem.input = point_of(input, "the nominal input");
    }
    return falsify(sys, problem, specs, {algorithm, max_time, n_const_inp});
}

/// LinearSys `identify` for Python.
auto aux_identify(const Trajectory &trajectories, const std::string &alg,
                  const py::kwargs &kwargs) {
    // the options of the algorithm are the keywords
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    return LinearSys::identify(trajectories, step_algorithm<alg::LinearIdentify>(alg, options));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_linear_sys(py::module_ &m) {

    py::class_<CanonicalForm> canonical = bind_linear_steps(m);
    py::class_<FalsifyRun>(m, "FalsifyRun", docs::FalsifyRun)
        .def_property_readonly(
            "x0", [](const FalsifyRun &r) { return values(r.x0); }, docs::FalsifyRun_x0)
        .def_property_readonly(
            "u", [](const FalsifyRun &r) { return matrix(r.u); }, docs::FalsifyRun_u)
        .def_property_readonly(
            "tu", [](const FalsifyRun &r) { return values(r.tu); }, docs::FalsifyRun_tu);
    py::class_<FalsifyResult>(m, "FalsifyResult", docs::FalsifyResult)
        .def_readonly("falsified", &FalsifyResult::falsified, docs::FalsifyResult_falsified)
        .def_readonly("robustness", &FalsifyResult::robustness, docs::FalsifyResult_robustness)
        .def_readonly("n_const_inp", &FalsifyResult::n_const_inp, docs::FalsifyResult_n_const_inp)
        .def_readonly("run", &FalsifyResult::run, docs::FalsifyResult_run);
    py::class_<LinearSys, ContDynamics> cls(m, "LinearSys", docs::LinearSys);
    canonical.def_readonly("sys", &CanonicalForm::sys, docs::CanonicalForm_sys);


    // Construction --------------------------------------------------------------------------------

    cls.def(
        py::init(&aux_from_matrices), py::arg("A"), py::arg("B") = py::none(),
        py::arg("C") = py::none(), py::arg("custom_backward") = false, py::kw_only(),
        py::arg("c") = py::none(), py::arg("D") = py::none(), py::arg("k") = py::none(),
        py::arg("E") = py::none(), py::arg("F") = py::none(),
        docs::
            LinearSys_LinearSys_Tensor_optionalTensor_optionalTensor_optionalTensor_optionalTensor_optionalTensor_optionalTensor_optionalTensor);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly(
           "A", [](const LinearSys &sys) { return matrix(sys.A()); }, docs::LinearSys_A)
        .def_property_readonly("B", &aux_term<&LinearSys::B>, docs::LinearSys_B)
        .def_property_readonly("c", &aux_term<&LinearSys::c>, docs::LinearSys_c)
        .def_property_readonly("C", &aux_term<&LinearSys::C>, docs::LinearSys_C)
        .def_property_readonly("D", &aux_term<&LinearSys::D>, docs::LinearSys_D)
        .def_property_readonly("k", &aux_term<&LinearSys::k>, docs::LinearSys_k)
        .def_property_readonly("E", &aux_term<&LinearSys::E>, docs::LinearSys_E)
        .def_property_readonly("F", &aux_term<&LinearSys::F>, docs::LinearSys_F)
        .def_property_readonly("disturbance_dim", &LinearSys::disturbance_dim,
                               docs::LinearSys_disturbance_dim)
        .def_property_readonly("noise_dim", &LinearSys::noise_dim, docs::LinearSys_noise_dim);


    // Operations ----------------------------------------------------------------------------------

    cls.def_static("generate_random", &LinearSys::generate_random, py::arg("rng"),
                   py::arg("state_dimension") = py::none(), py::arg("input_dimension") = py::none(),
                   py::arg("output_dimension") = py::none(), py::arg("real_interval") = py::none(),
                   py::arg("imaginary_interval") = py::none(), docs::LinearSys_generate_random)
        .def("is_canonical_form", &LinearSys::is_canonical_form, docs::LinearSys_is_canonical_form)
        .def("isequal", &LinearSys::isequal, py::arg("other"), py::arg("tol") = py::none(),
             docs::LinearSys_isequal)
        .def("__eq__", &aux_eq)
        .def("__ne__", &aux_ne)
        .def("linear_sys_dt", &LinearSys::linear_sys_dt, py::arg("time_step"),
             docs::LinearSys_linear_sys_dt)
        .def("nonlinear_sys", &LinearSys::nonlinear_sys, docs::LinearSys_nonlinear_sys)
        .def("validate",
             static_cast<void (LinearSys::*)(const ReachProblem<> &) const>(&LinearSys::validate),
             py::arg("problem"), docs::LinearSys_validate_ReachProblem)
        .def("validate", &LinearSys::validate<ReachProblem<PolyZonotope>>, py::arg("problem"),
             docs::LinearSys_validate_P);


    // Simulation ----------------------------------------------------------------------------------

    cls.def("simulate", &aux_simulate, docs::LinearSys_simulate_SimulationProblem_LinearSimulate)
        .def("simulate_random", &aux_simulate_random,
             docs::LinearSys_simulate_random_ReachProblemSet_LinearSimulateRandom_int64t_Rng);


    // Reachability --------------------------------------------------------------------------------

    cls.def("affine_solution", &aux_affine_solution, py::arg("X"), py::arg("u"),
            py::arg("time_step"), py::arg("taylor_terms"), docs::LinearSys_affine_solution)
        .def("canonical_form", &aux_canonical_form, py::arg("U"), py::arg("u_vec") = py::none(),
             py::arg("W") = py::none(), py::arg("V") = py::none(), py::arg("v_vec") = py::none(),
             docs::LinearSys_canonical_form)
        .def("correction_matrix_input", &LinearSys::correction_matrix_input, py::arg("time_step"),
             py::arg("taylor_terms"), docs::LinearSys_correction_matrix_input)
        .def("correction_matrix_state", &LinearSys::correction_matrix_state, py::arg("time_step"),
             py::arg("taylor_terms"), docs::LinearSys_correction_matrix_state)
        .def("error_solution_adaptive", &aux_error_solution_adaptive, py::arg("Vdyn"),
             py::arg("time_step"), py::arg("zeta_tabs"), py::arg("Vstat") = py::none(),
             py::arg("taylor_terms") = py::none(), docs::LinearSys_error_solution_adaptive)
        .def("expm_remainder", &LinearSys::expm_remainder, py::arg("time_step"),
             py::arg("taylor_terms"), docs::LinearSys_expm_remainder)
        .def("homogeneous_solution", &LinearSys::homogeneous_solution, py::arg("X"),
             py::arg("time_step"), py::arg("taylor_terms"), docs::LinearSys_homogeneous_solution)
        .def("init_reach", &aux_init_reach, py::arg("R_init"), py::arg("U") = py::none(),
             py::arg("u_trans") = py::none(), py::arg("alg") = "standard",
             docs::LinearSys_init_reach)
        .def("one_step", &aux_one_step, py::arg("X"), py::arg("U"), py::arg("u"),
             py::arg("time_step"), py::arg("taylor_terms"), docs::LinearSys_one_step)
        .def("output_set", &aux_output_set, py::arg("R"), py::arg("input_set") = py::none(),
             py::arg("noise_set") = py::none(), docs::LinearSys_output_set_ReachSet_ReachProblem)
        .def("particular_solution_constant", &LinearSys::particular_solution_constant, py::arg("U"),
             py::arg("time_step"), py::arg("taylor_terms"),
             docs::LinearSys_particular_solution_constant)
        .def("particular_solution_time_varying", &LinearSys::particular_solution_time_varying,
             py::arg("U"), py::arg("time_step"), py::arg("taylor_terms"),
             docs::LinearSys_particular_solution_time_varying)
        .def("post", &aux_post, py::arg("state"), py::arg("alg") = "standard", docs::LinearSys_post)
        .def("reach", &aux_reach, docs::LinearSys_reach_ReachProblem_ReachOfLinearSys)
        .def("trajectory_error", &aux_trajectory_error, py::arg("f"), py::arg("u"), py::arg("R0"),
             py::arg("t_min"), py::arg("t_max"), py::arg("t_c"), py::arg("order"), py::arg("n"),
             docs::LinearSys_trajectory_error)
        .def("reach_backward", &aux_reach_backward, py::arg("target_set"), py::arg("t_final"),
             py::arg("input_set") = py::none(), py::arg("disturbance_set") = py::none(),
             py::arg("alg") = py::none(),
             docs::LinearSys_reach_backward_BackwardProblem_BackwardOf);


    // Verification --------------------------------------------------------------------------------

    cls.def("verify", &aux_verify,
            docs::LinearSys_verify_ReachProblem_vectorSpecification_LinearVerify)
        .def("falsify", &aux_falsify, py::arg("specs"), py::arg("initial_set"), py::arg("t_final"),
             py::arg("input_set") = py::none(), py::arg("t_start") = 0.0,
             py::arg("input") = py::none(), py::arg("algorithm") = "single_opt",
             py::arg("max_time") = 600.0, py::arg("n_const_inp") = py::none(), docs::falsify);


    // Conformance and identification --------------------------------------------------------------

    cls.def_static("identify", &aux_identify, py::arg("trajectories"), py::arg("alg") = "dmd",
                   docs::LinearSys_identify_Trajectory_LinearIdentify);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
