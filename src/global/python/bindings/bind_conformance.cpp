// bind_conformance - the Python binding of conformance
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/conform.h"
#include "cora/dynamics/dynamics/algorithms/linear_identify.h"
#include "cora/dynamics/dynamics/algorithms/set_operations.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/dynamics/falsify.h"
#include "cora/dynamics/dynamics/test_suite.h"
#include "cora/dynamics/linear_sys_dt/algorithms/discrete_standard.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_isconform.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_observe.h"
#include "cora/dynamics/linear_sys_dt/algorithms/observe_problem.h"
#include "cora/dynamics/linear_sys_dt/conf_synth_gray.h"
#include "cora/dynamics/linear_sys_dt/conform_gray.h"
#include "cora/dynamics/nonlinear_sys/conform_rrt.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The tensor, or none if it is not defined (a system without inputs has no B and D).
std::optional<Tensor> defined_or_none(const Tensor &t) {
    return t.defined() ? std::optional<Tensor>(t) : std::nullopt;
}

/// DataPoints `dx` for Python.
auto aux_data_points_dx(const DataPoints &P) {
    return optional_values(P.dx.defined() ? std::optional<Tensor>(P.dx) : std::nullopt);
}

/// DataPoints `u` for Python.
auto aux_data_points_u(const DataPoints &P) {
    return optional_values(P.u.defined() ? std::optional<Tensor>(P.u) : std::nullopt);
}

/// A Trajectory from Python arguments.
auto aux_trajectory_from_arrays(const py::object &u, const py::object &x, const py::object &y,
                                std::vector<double> t, std::optional<double> time_step,
                                std::string name) {
    // the arrays as they come: torch keeps its device and its gradients
    return Trajectory(optional_array(u, "u"), optional_array(x, "x"), optional_array(y, "y"),
                      std::move(t), time_step, std::move(name));
}

/// Trajectory `points_at` for Python.
auto aux_trajectory_points_at(const Trajectory &T, int64_t k, bool outputs) {
    return values(T.points_at(k, outputs));
}

/// Trajectory `points` for Python.
auto aux_trajectory_points(const Trajectory &T, bool outputs) {
    py::list out;
    for (const Tensor &x : T.points(outputs)) {
        out.append(values(x));
    }
    return out;
}

/// Trajectory `with_locations` for Python.
auto aux_trajectory_with_locations(const Trajectory &T, const py::object &locations) {
    return T.with_locations(tensor_of(locations, "locations"));
}

/// Trajectory `from_points` for Python.
auto aux_trajectory_from_points(const std::vector<py::object> &x, std::vector<double> t,
                                std::optional<double> time_step, const std::vector<py::object> &y) {
    // the points per time point, as the rows of C++'s from_points
    std::vector<Tensor> xs, ys;
    for (const py::object &a : x) {
        xs.push_back(point_of(a, "x"));
    }
    for (const py::object &a : y) {
        ys.push_back(point_of(a, "y"));
    }
    return Trajectory::from_points(xs, std::move(t), time_step, ys);
}

/// A LinearSysDT from Python arguments.
auto aux_linear_sys_dt_from_matrices(const py::object &A, double time_step, const py::object &B,
                                     const py::object &c, const py::object &C, const py::object &D,
                                     const py::object &k, const py::object &E,
                                     const py::object &F) {
    // every matrix but A may be absent
    return LinearSysDT(matrix_of(A, "A"), optional_array(B, "B"), optional_array(c, "c"),
                       optional_array(C, "C"), optional_array(D, "D"), optional_array(k, "k"),
                       optional_array(E, "E"), optional_array(F, "F"), time_step);
}

/// LinearSysDT `simulate` for Python.
auto aux_linear_sys_dt_simulate(const LinearSysDT &s, const py::object &x0, double t_final,
                                const py::object &u, const py::object &w, const py::object &v) {
    return s.simulate(point_of(x0, "x0"), t_final, optional_array(u, "u"), optional_array(w, "w"),
                      optional_array(v, "v"));
}

/// LinearSysDT `reach` for Python.
auto aux_linear_sys_dt_reach(const LinearSysDT &s, const py::object &initial_set, double t_final,
                             const std::optional<Zonotope> &input_set,
                             const std::optional<Zonotope> &disturbance_set,
                             const std::optional<Zonotope> &noise_set, const py::object &input,
                             int zonotope_order) {
    // the sets stay in the class of the initial set, looked at once
    const cora::detail::NamedCall call("LinearSysDT.reach"); // the messages name the Python call
    return alg::dispatch_set<alg::DiscreteStandardOperations, Zonotope, PolyZonotope>(
        set_of(initial_set), "its steps", [&](const auto &X0) {
            using S = std::decay_t<decltype(X0)>;
            const ReachProblem<S> problem{
                X0, input_set, t_final, disturbance_set, noise_set, optional_array(input, "input")};
            return py::cast(
                s.reach(problem, alg::DiscreteStandard{.zonotope_order = zonotope_order}));
        });
}

/// LinearSysDT `output_set` for Python.
auto aux_linear_sys_dt_output_set(const LinearSysDT &s, const ReachSet<> &R,
                                  const std::optional<Zonotope> &input_set,
                                  const std::optional<Zonotope> &noise_set,
                                  const py::object &input) {
    return s.output_set(
        R, reach_problem(std::nullopt, input_set, std::nullopt, noise_set, input, 0.0));
}

/// LinearSysDT `general_output_model` for Python.
auto aux_linear_sys_dt_general_output_model(const LinearSysDT &s, int64_t steps,
                                            const py::object &x0, const py::object &u) {
    return s.general_output_model(steps, optional_array(x0, "x0"), optional_array(u, "u"));
}

/// LinearSysDT `identify` for Python.
auto aux_linear_sys_dt_identify(const Trajectory &trajectories, const std::string &alg,
                                std::optional<double> time_step, const py::kwargs &kwargs) {
    // the options of the algorithm are the keywords
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    return LinearSysDT::identify(trajectories, step_algorithm<alg::LinearIdentify>(alg, options),
                                 time_step);
}

/// LinearSysDT `conform` for Python.
auto aux_linear_sys_dt_conform(const LinearSysDT &s, const Trajectory &test_suite,
                               const Zonotope &initial_set,
                               const std::optional<Zonotope> &input_set,
                               const std::optional<Zonotope> &disturbance_set,
                               const std::optional<Zonotope> &noise_set, double t_final,
                               const std::string &alg, const py::kwargs &kwargs) {
    // the options of the algorithm are the keywords
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    return s.conform(
        test_suite,
        reach_problem(initial_set, input_set, disturbance_set, noise_set, py::none(), t_final),
        step_algorithm<alg::Conform>(alg, options));
}

/// `falsify` of a black box for Python: simulate(x0, u) returns a Trajectory.
FalsifyResult aux_falsify_black_box(const py::function &simulate,
                                    const std::vector<specification::Specification> &specs,
                                    const py::object &initial_set, double t_final,
                                    const py::object &input_set, double t_start,
                                    const py::object &input, const std::string &algorithm,
                                    double max_time, std::optional<int64_t> n_const_inp,
                                    double big_m) {
    const FalsifySimulation run = [&](const Tensor &x0, const Tensor &u) {
        return simulate(values(x0), values(u)).cast<Trajectory>();
    };
    return falsify(run, falsify_problem(initial_set, t_final, input_set, t_start, input), specs,
                   {algorithm, max_time, n_const_inp, std::nullopt, big_m});
}

/// `conf_synth_gray` for Python: sys_of_p is called with the list of all parameters.
auto aux_conf_synth_gray(const py::function &sys_of_p, const Trajectory &test_suite,
                         const Zonotope &initial_set, const std::vector<double> &p0,
                         const std::vector<int64_t> &free, const std::vector<double> &lb,
                         const std::vector<double> &ub, const std::optional<Zonotope> &input_set,
                         const std::optional<Zonotope> &disturbance_set,
                         const std::optional<Zonotope> &noise_set, double t_final,
                         int max_evaluations, const std::string &alg, const py::kwargs &kwargs) {
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    const ConfSynthGray r = conf_synth_gray(
        [&](const std::vector<double> &p) { return py::cast<LinearSysDT>(sys_of_p(p)); },
        test_suite,
        reach_problem(initial_set, input_set, disturbance_set, noise_set, py::none(), t_final),
        {p0, free, lb, ub, max_evaluations}, step_algorithm<alg::Conform>(alg, options));
    return py::make_tuple(r.p, r.sys, r.result, r.evaluations);
}

/// `conform_gray` for Python: set_p(p, initial_set, input_set) returns the two sets of p.
template <class Sys>
auto aux_conform_gray(const Sys &sys, const Trajectory &test_suite, const Zonotope &initial_set,
                      const std::optional<Zonotope> &input_set, double t_final,
                      const std::string &type, const std::optional<std::vector<double>> &p0,
                      const py::object &set_p, double cp_lim, int max_evaluations,
                      const std::string &alg, const py::kwargs &kwargs) {
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    ConformGrayOptions gray{
        .type = type, .p0 = p0, .cp_lim = cp_lim, .max_evaluations = max_evaluations};
    if (!set_p.is_none()) {
        gray.set_p = [&set_p](const std::vector<double> &p, const ReachProblem<> &problem) {
            const py::tuple sets = set_p(p, problem.initial_set, problem.input_set);
            ReachProblem<> out = problem;
            out.initial_set = sets[0].cast<Zonotope>();
            out.input_set = sets[1].cast<std::optional<Zonotope>>();
            return out;
        };
    }
    const ConformGrayResult r = conform_gray(
        sys, test_suite,
        reach_problem(initial_set, input_set, std::nullopt, std::nullopt, py::none(), t_final),
        gray, step_algorithm<alg::Conform>(alg, options));
    return py::make_tuple(r.p, r.result, r.evaluations);
}

/// The options of isconform_rrt and conform_rrt of the keywords.
ConformRrtOptions aux_rrt_options(int taylor_terms, int zonotope_order, int tensor_order,
                                  int time_step_divider, int post_processing_order) {
    return {.reach = {.taylor_terms = taylor_terms,
                      .zonotope_order = zonotope_order,
                      .tensor_order = tensor_order},
            .time_step_divider = time_step_divider,
            .post_processing_order = post_processing_order};
}

/// `isconform_rrt` for Python.
auto aux_isconform_rrt(const NonlinearSys &sys, const Trajectory &test_suite,
                       const Zonotope &initial_set, const std::optional<Zonotope> &input_set,
                       int time_step_divider, int post_processing_order, int taylor_terms,
                       int zonotope_order, int tensor_order) {
    return isconform_rrt(
        sys, test_suite,
        reach_problem(initial_set, input_set, std::nullopt, std::nullopt, py::none(), 0.0),
        aux_rrt_options(taylor_terms, zonotope_order, tensor_order, time_step_divider,
                        post_processing_order));
}

/// `conform_rrt` for Python.
auto aux_conform_rrt(const NonlinearSys &sys, const Trajectory &test_suite,
                     const Zonotope &initial_set, const Zonotope &input_set,
                     const std::vector<double> &increment,
                     const std::vector<int64_t> &increment_index, int max_iterations,
                     int time_step_divider, int taylor_terms, int zonotope_order,
                     int tensor_order) {
    ConformRrtOptions options =
        aux_rrt_options(taylor_terms, zonotope_order, tensor_order, time_step_divider, 1);
    options.increment = increment;
    options.increment_index = increment_index;
    options.max_iterations = max_iterations;
    return conform_rrt(sys, test_suite,
                       reach_problem(initial_set, std::optional(input_set), std::nullopt,
                                     std::nullopt, py::none(), 0.0),
                       options);
}

/// LinearSysDT `isconform` for Python.
auto aux_linear_sys_dt_isconform(const LinearSysDT &s, const Trajectory &test_suite,
                                 const Zonotope &initial_set,
                                 const std::optional<Zonotope> &input_set,
                                 const std::optional<Zonotope> &disturbance_set,
                                 const std::optional<Zonotope> &noise_set, double t_final, Tol tol,
                                 const std::string &alg, const py::kwargs &kwargs) {
    // the options of the algorithm are the keywords
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    return s.isconform(
        test_suite,
        reach_problem(initial_set, input_set, disturbance_set, noise_set, py::none(), t_final),
        step_algorithm<alg::LinearIsconform>(alg, options), tol);
}

/// `create_test_suite` for Python: the sets of the problem and the options as keywords.
Trajectory aux_create_test_suite(const DiscDynamics &sys, const Zonotope &initial_set, int64_t n_k,
                                 int64_t n_m, int64_t n_s, const std::optional<Zonotope> &input_set,
                                 double p_extr, const std::vector<std::string> &input_curve,
                                 const std::optional<Interval> &curve_set,
                                 const std::optional<Zonotope> &state_set,
                                 std::optional<std::reference_wrapper<Rng>> rng) {
    // the options, a state set as a set
    TestSuiteOptions options{.p_extr = p_extr, .input_curve = input_curve, .curve_set = curve_set};
    if (state_set) {
        options.state_set = Set(*state_set);
    }
    // the draws from rng, or from a fresh seeded one
    Rng fresh(kSeed);
    return create_test_suite(sys,
                             ReachProblem<>{.initial_set = initial_set, .input_set = input_set},
                             n_k, n_m, n_s, options, rng ? rng->get() : fresh);
}

/// LinearSysDT `observe` for Python: the problem as keywords, the observer by name.
auto aux_linear_sys_dt_observe(const LinearSysDT &s, const py::object &initial_set,
                               const py::object &measurements, const py::object &disturbance_set,
                               const py::object &noise_set, const py::object &input,
                               const std::string &alg, const py::kwargs &kwargs) {
    const cora::detail::NamedCall call("LinearSysDT.observe"); // the messages name the Python call
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    const ObserveProblem problem =
        observe_problem(initial_set, measurements, disturbance_set, noise_set, input);
    return s.observe(problem, step_algorithm<alg::LinearObserve>(alg, options));
}

/// LinearSysDT `simulate_constrained` for Python: a fresh Rng(kSeed) without rng.
auto aux_linear_sys_dt_simulate_constrained(const LinearSysDT &s, const py::object &x0,
                                            const std::vector<Zonotope> &targets,
                                            const Zonotope &input_set,
                                            const std::optional<Zonotope> &disturbance_set,
                                            const std::optional<Zonotope> &noise_set,
                                            std::optional<std::reference_wrapper<cora::Rng>> rng) {
    cora::Rng fresh(cora::kSeed);
    return s.simulate_constrained(point_of(x0, "x0"), targets, input_set, disturbance_set,
                                  noise_set, rng ? rng->get() : fresh);
}

/// LinearSysDT `simulate_random` "constrained" for Python: a fresh Rng(kSeed) without rng.
auto aux_linear_sys_dt_simulate_random(const LinearSysDT &s, const Zonotope &initial_set,
                                       const std::vector<Zonotope> &targets,
                                       const Zonotope &input_set, int64_t num_samples,
                                       const std::optional<Zonotope> &disturbance_set,
                                       const std::optional<Zonotope> &noise_set, double frac_vert,
                                       std::optional<std::reference_wrapper<cora::Rng>> rng) {
    cora::Rng fresh(cora::kSeed);
    ReachProblem<> problem{.initial_set = initial_set, .input_set = input_set};
    problem.disturbance_set = disturbance_set;
    problem.noise_set = noise_set;
    return s.simulate_random(problem, targets, num_samples, rng ? rng->get() : fresh, frac_vert);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// Trajectories, the discrete-time linear system, and conformance and identification.
void bind_conformance(py::module_ &m) {
    // DataPoints ----------------------------------------------------------------------------------

    py::class_<DataPoints>(m, "DataPoints", docs::DataPoints)
        .def_property_readonly(
            "x", [](const DataPoints &P) { return values(P.x); }, docs::DataPoints_x)
        .def_property_readonly(
            "x_next", [](const DataPoints &P) { return values(P.x_next); }, docs::DataPoints_x_next)
        .def_property_readonly("dx", &aux_data_points_dx, docs::DataPoints_dx)
        .def_property_readonly("u", &aux_data_points_u, docs::DataPoints_u);


    // Trajectory ----------------------------------------------------------------------------------

    py::class_<Trajectory>(m, "Trajectory", docs::Trajectory)
        .def(py::init(&aux_trajectory_from_arrays), py::arg("u") = py::none(),
             py::arg("x") = py::none(), py::arg("y") = py::none(),
             py::arg("t") = std::vector<double>(), py::arg("time_step") = py::none(),
             py::arg("name") = "", docs::Trajectory_Trajectory)
        .def_property_readonly(
            "u", [](const Trajectory &T) { return optional_values(T.u()); }, docs::Trajectory_u)
        .def_property_readonly(
            "x", [](const Trajectory &T) { return optional_values(T.x()); }, docs::Trajectory_x)
        .def_property_readonly(
            "y", [](const Trajectory &T) { return optional_values(T.y()); }, docs::Trajectory_y)
        .def_property_readonly("t", &Trajectory::t, docs::Trajectory_t)
        .def_property_readonly("time_step", &Trajectory::time_step, docs::Trajectory_time_step)
        .def_property_readonly("name", &Trajectory::name, docs::Trajectory_name)
        .def_property_readonly("num_trajectories", &Trajectory::num_trajectories,
                               docs::Trajectory_num_trajectories)
        .def_property_readonly("num_samples", &Trajectory::num_samples,
                               docs::Trajectory_num_samples)
        .def_property_readonly("num_steps", &Trajectory::num_steps, docs::Trajectory_num_steps)
        .def_property_readonly("constant_time_step", &Trajectory::constant_time_step,
                               docs::Trajectory_constant_time_step)
        .def(
            "initial_state", [](const Trajectory &T) { return values(T.initial_state()); },
            docs::Trajectory_initial_state)
        .def("points_at", &aux_trajectory_points_at, py::arg("k"), py::arg("outputs") = false,
             docs::Trajectory_points_at)
        .def("points", &aux_trajectory_points, py::arg("outputs") = false, docs::Trajectory_points)
        .def_property_readonly(
            "locations", [](const Trajectory &T) { return optional_values(T.locations()); },
            docs::Trajectory_locations)
        .def("with_locations", &aux_trajectory_with_locations, py::arg("locations"),
             docs::Trajectory_with_locations)
        .def_static("from_points", &aux_trajectory_from_points, py::arg("x"),
                    py::arg("t") = std::vector<double>(), py::arg("time_step") = py::none(),
                    py::arg("y") = std::vector<py::object>(), docs::Trajectory_from_points)
        .def_static("concat", &Trajectory::concat, py::arg("parts"), docs::Trajectory_concat)
        .def("uniform_time_step", &Trajectory::uniform_time_step, py::arg("time_step") = py::none(),
             docs::Trajectory_uniform_time_step)
        .def("data_points", &Trajectory::data_points, py::arg("derivatives") = true,
             docs::Trajectory_data_points);
    auto trajectory = py::reinterpret_borrow<py::class_<Trajectory>>(m.attr("Trajectory"));
    def_display(trajectory);


    // GeneralOutputModel --------------------------------------------------------------------------

    py::class_<GeneralOutputModel>(m, "GeneralOutputModel", docs::GeneralOutputModel)
        .def_property_readonly(
            "A", [](const GeneralOutputModel &G) { return optional_values(defined_or_none(G.A)); },
            docs::GeneralOutputModel_A)
        .def_property_readonly(
            "B", [](const GeneralOutputModel &G) { return optional_values(defined_or_none(G.B)); },
            docs::GeneralOutputModel_B)
        .def_property_readonly(
            "C", [](const GeneralOutputModel &G) { return optional_values(defined_or_none(G.C)); },
            docs::GeneralOutputModel_C)
        .def_property_readonly(
            "D", [](const GeneralOutputModel &G) { return optional_values(defined_or_none(G.D)); },
            docs::GeneralOutputModel_D)
        .def_property_readonly(
            "x", [](const GeneralOutputModel &G) { return optional_values(G.x); },
            docs::GeneralOutputModel_x)
        .def_property_readonly(
            "y", [](const GeneralOutputModel &G) { return optional_values(G.y); },
            docs::GeneralOutputModel_y)
        .def_property_readonly(
            "F", [](const GeneralOutputModel &G) { return optional_values(G.F); },
            docs::GeneralOutputModel_F)
        .def_property_readonly(
            "E", [](const GeneralOutputModel &G) { return optional_values(G.E); },
            docs::GeneralOutputModel_E);


    // ConformResult -------------------------------------------------------------------------------

    py::class_<ConformResult>(m, "ConformResult", docs::ConformResult)
        .def_readonly("sets", &ConformResult::sets, docs::ConformResult_sets)
        .def_property_readonly(
            "cost", [](const ConformResult &r) { return values(r.cost); }, docs::ConformResult_cost)
        .def_property_readonly(
            "scaling", [](const ConformResult &r) { return values(r.scaling); },
            docs::ConformResult_scaling)
        .def_property_readonly(
            "deviations", [](const ConformResult &r) { return values(r.deviations); },
            docs::ConformResult_deviations)
        .def_readonly("feasible", &ConformResult::feasible, docs::ConformResult_feasible)
        .def_readonly("outliers", &ConformResult::outliers, docs::ConformResult_outliers);


    // ConformCheck --------------------------------------------------------------------------------

    py::class_<ConformCheck>(m, "ConformCheck", docs::ConformCheck)
        .def_readonly("conform", &ConformCheck::conform, docs::ConformCheck_conform)
        .def_property_readonly(
            "deviations", [](const ConformCheck &c) { return values(c.deviations); },
            docs::ConformCheck_deviations)
        .def_property_readonly(
            "inside", [](const ConformCheck &c) { return values(c.inside); },
            docs::ConformCheck_inside)
        .def("__bool__", [](const ConformCheck &c) { return c.conform; }, "conform");


    // LinearSysDT ---------------------------------------------------------------------------------

    py::class_<LinearSysDT, DiscDynamics>(m, "LinearSysDT", docs::LinearSysDT)
        .def(
            py::init(&aux_linear_sys_dt_from_matrices), py::arg("A"), py::arg("time_step"),
            py::arg("B") = py::none(), py::arg("c") = py::none(), py::arg("C") = py::none(),
            py::arg("D") = py::none(), py::arg("k") = py::none(), py::arg("E") = py::none(),
            py::arg("F") = py::none(),
            docs::
                LinearSysDT_LinearSysDT_Tensor_optionalTensor_optionalTensor_optionalTensor_optionalTensor_optionalTensor_optionalTensor_optionalTensor_double)
        .def_property_readonly(
            "A", [](const LinearSysDT &s) { return values(s.A()); }, docs::LinearSysDT_A)
        .def_property_readonly(
            "B", [](const LinearSysDT &s) { return optional_values(s.B()); }, docs::LinearSysDT_B)
        .def_property_readonly(
            "c", [](const LinearSysDT &s) { return optional_values(s.c()); }, docs::LinearSysDT_c)
        .def_property_readonly(
            "C", [](const LinearSysDT &s) { return optional_values(s.C()); }, docs::LinearSysDT_C)
        .def_property_readonly(
            "D", [](const LinearSysDT &s) { return optional_values(s.D()); }, docs::LinearSysDT_D)
        .def_property_readonly(
            "k", [](const LinearSysDT &s) { return optional_values(s.k()); }, docs::LinearSysDT_k)
        .def_property_readonly(
            "E", [](const LinearSysDT &s) { return optional_values(s.E()); }, docs::LinearSysDT_E)
        .def_property_readonly(
            "F", [](const LinearSysDT &s) { return optional_values(s.F()); }, docs::LinearSysDT_F)
        .def("simulate", &aux_linear_sys_dt_simulate, py::arg("x0"), py::arg("t_final"),
             py::arg("u") = py::none(), py::arg("w") = py::none(), py::arg("v") = py::none(),
             docs::LinearSysDT_simulate)
        .def("reach", &aux_linear_sys_dt_reach, py::arg("initial_set"), py::arg("t_final"),
             py::arg("input_set") = py::none(), py::arg("disturbance_set") = py::none(),
             py::arg("noise_set") = py::none(), py::arg("input") = py::none(),
             py::arg("zonotope_order") = 50,
             docs::LinearSysDT_reach_ReachProblem_ReachOfLinearSysDT)
        .def("output_set", &aux_linear_sys_dt_output_set, py::arg("R"),
             py::arg("input_set") = py::none(), py::arg("noise_set") = py::none(),
             py::arg("input") = py::none(), docs::LinearSysDT_output_set_ReachSet_ReachProblem)
        .def("general_output_model", &aux_linear_sys_dt_general_output_model, py::arg("steps"),
             py::arg("x0") = py::none(), py::arg("u") = py::none(),
             docs::LinearSysDT_general_output_model)
        .def_static("identify", &aux_linear_sys_dt_identify, py::arg("trajectories"),
                    py::arg("alg") = "dmd", py::arg("time_step") = py::none(),
                    docs::LinearSysDT_identify_Trajectory_LinearIdentify_optionaldouble)
        .def("conform", &aux_linear_sys_dt_conform, py::arg("test_suite"), py::arg("initial_set"),
             py::arg("input_set") = py::none(), py::arg("disturbance_set") = py::none(),
             py::arg("noise_set") = py::none(), py::arg("t_final") = 0.0, py::arg("alg") = "white",
             docs::LinearSysDT_conform_Trajectory_ReachProblem_Conform)
        .def("isconform", &aux_linear_sys_dt_isconform, py::arg("test_suite"),
             py::arg("initial_set"), py::arg("input_set") = py::none(),
             py::arg("disturbance_set") = py::none(), py::arg("noise_set") = py::none(),
             py::arg("t_final") = 0.0, py::arg("tol") = py::none(), py::arg("alg") = "dyn",
             docs::LinearSysDT_isconform_Trajectory_ReachProblem_LinearIsconform_Tol)
        .def("observe", &aux_linear_sys_dt_observe, py::arg("initial_set"), py::arg("measurements"),
             py::arg("disturbance_set") = py::none(), py::arg("noise_set") = py::none(),
             py::arg("input") = py::none(), py::arg("alg") = "frad_a",
             docs::LinearSysDT_observe_ObserveProblem_LinearObserve)
        .def("simulate_constrained", &aux_linear_sys_dt_simulate_constrained, py::arg("x0"),
             py::arg("targets"), py::arg("input_set"), py::arg("disturbance_set") = py::none(),
             py::arg("noise_set") = py::none(), py::arg("rng") = py::none(),
             docs::LinearSysDT_simulate_constrained)
        .def("simulate_random", &aux_linear_sys_dt_simulate_random, py::arg("initial_set"),
             py::arg("targets"), py::arg("input_set"), py::arg("num_samples"),
             py::arg("disturbance_set") = py::none(), py::arg("noise_set") = py::none(),
             py::arg("frac_vert") = 0.5, py::arg("rng") = py::none(),
             docs::LinearSysDT_simulate_random)
        .def("falsify", &falsify_of<LinearSysDT>, py::arg("specs"), py::arg("initial_set"),
             py::arg("t_final"), py::arg("input_set") = py::none(), py::arg("t_start") = 0.0,
             py::arg("input") = py::none(), py::arg("algorithm") = "single_opt",
             py::arg("max_time") = 600.0, py::arg("n_const_inp") = py::none(),
             py::arg("time_step") = py::none(), py::arg("big_m") = 1000.0,
             docs::falsify_LinearSysDT_FalsifyProblem_vectorSpecification_FalsifyOptions);


    // Test suites ---------------------------------------------------------------------------------

    m.def("falsify", &aux_falsify_black_box, py::arg("simulate"), py::arg("specs"),
          py::arg("initial_set"), py::arg("t_final"), py::arg("input_set") = py::none(),
          py::arg("t_start") = 0.0, py::arg("input") = py::none(), py::arg("algorithm") = "koopman",
          py::arg("max_time") = 600.0, py::arg("n_const_inp") = py::none(),
          py::arg("big_m") = 1000.0,
          docs::falsify_FalsifySimulation_FalsifyProblem_vectorSpecification_FalsifyOptions);
    m.def("conf_synth_gray", &aux_conf_synth_gray, py::arg("sys_of_p"), py::arg("test_suite"),
          py::arg("initial_set"), py::arg("p0"), py::arg("free"), py::arg("lb"), py::arg("ub"),
          py::arg("input_set") = py::none(), py::arg("disturbance_set") = py::none(),
          py::arg("noise_set") = py::none(), py::arg("t_final") = 0.0,
          py::arg("max_evaluations") = 1000, py::arg("alg") = "white", docs::conf_synth_gray);

    m.def("conform_gray", &aux_conform_gray<LinearSysDT>, py::arg("sys"), py::arg("test_suite"),
          py::arg("initial_set"), py::arg("input_set") = py::none(), py::arg("t_final") = 0.0,
          py::arg("type") = "graySim", py::arg("p0") = py::none(), py::arg("set_p") = py::none(),
          py::arg("cp_lim") = std::numeric_limits<double>::infinity(),
          py::arg("max_evaluations") = 1000, py::arg("alg") = "white",
          docs::conform_gray_LinearSysDT_Trajectory_ReachProblem_ConformGrayOptions_Conform);
    m.def("conform_gray", &aux_conform_gray<NonlinearSysDT>, py::arg("sys"), py::arg("test_suite"),
          py::arg("initial_set"), py::arg("input_set") = py::none(), py::arg("t_final") = 0.0,
          py::arg("type") = "graySim", py::arg("p0") = py::none(), py::arg("set_p") = py::none(),
          py::arg("cp_lim") = std::numeric_limits<double>::infinity(),
          py::arg("max_evaluations") = 1000, py::arg("alg") = "white",
          docs::conform_gray_NonlinearSysDT_Trajectory_ReachProblem_ConformGrayOptions_Conform);
    m.def("isconform_rrt", &aux_isconform_rrt, py::arg("sys"), py::arg("test_suite"),
          py::arg("initial_set"), py::arg("input_set") = py::none(),
          py::arg("time_step_divider") = 1, py::arg("post_processing_order") = 1,
          py::arg("taylor_terms") = 4, py::arg("zonotope_order") = 50, py::arg("tensor_order") = 2,
          docs::isconform_rrt);
    m.def("conform_rrt", &aux_conform_rrt, py::arg("sys"), py::arg("test_suite"),
          py::arg("initial_set"), py::arg("input_set"), py::arg("increment"),
          py::arg("increment_index"), py::arg("max_iterations") = 100,
          py::arg("time_step_divider") = 1, py::arg("taylor_terms") = 4,
          py::arg("zonotope_order") = 50, py::arg("tensor_order") = 2, docs::conform_rrt);

    m.def(
        "create_test_suite", &aux_create_test_suite, py::arg("sys"), py::arg("initial_set"),
        py::arg("n_k"), py::arg("n_m"), py::arg("n_s"), py::arg("input_set") = py::none(),
        py::arg("p_extr") = 0.0, py::arg("input_curve") = std::vector<std::string>{"randn"},
        py::arg("curve_set") = py::none(), py::arg("state_set") = py::none(),
        py::arg("rng") = py::none(),
        docs::
            create_test_suite_DiscDynamics_ReachProblem_int64t_int64t_int64t_TestSuiteOptions_Rng);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
