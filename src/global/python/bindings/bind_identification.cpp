// bind_identification - the Python binding of identification
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/conform.h"
#include "cora/cont_dynamics/algorithms/discrete_linearization.h"
#include "cora/cont_dynamics/algorithms/discrete_reach.h"
#include "cora/cont_dynamics/algorithms/linear_identify.h"
#include "cora/cont_dynamics/algorithms/nonlinear_identify.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tolerance.h"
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

/// The templates of identify from keywords: the kind, whether the inputs enter linearly, phi.
IdentifyBasis identify_basis(const std::string &basis, bool input_affine, const py::object &phi) {
    IdentifyBasis b{.kind = basis, .input_affine = input_affine};
    if (!phi.is_none()) {
        // phi(x, u) returns a list of Expr; it runs on symbolic states and inputs
        const py::function fn = phi.cast<py::function>();
        b.phi = [fn](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return fn(x, u).cast<std::vector<Expr>>();
        };
    }
    return b;
}

/// The keywords as a dict (the options of an algorithm).
py::dict algorithm_options(const py::kwargs &kwargs) {
    py::dict options;
    for (const auto &item : kwargs) {
        options[item.first] = item.second;
    }
    return options;
}

/// conform(test_suite, initial_set, ...) of a system S with the options as keywords.
template <class S>
void def_conform(py::class_<S> &c, const char *doc) {
    c.def(
        "conform",
        [](const S &s, const Trajectory &test_suite, const Zonotope &initial_set,
           const std::optional<Zonotope> &input_set, const std::optional<Zonotope> &disturbance_set,
           const std::optional<Zonotope> &noise_set, double t_final, const std::string &alg,
           const py::kwargs &kwargs) {
            return s.conform(
                test_suite,
                reach_problem(initial_set, input_set, disturbance_set, noise_set, py::none(),
                              t_final),
                step_algorithm<alg::Conform>(alg, algorithm_options(kwargs), "conform"));
        },
        py::arg("test_suite"), py::arg("initial_set"), py::arg("input_set") = py::none(),
        py::arg("disturbance_set") = py::none(), py::arg("noise_set") = py::none(),
        py::arg("t_final") = 0.0, py::arg("alg") = "white", doc);
}

/// identification `identify` for Python.
auto aux_nonlinear_sys_identify(const Trajectory &T, const std::string &alg,
                                const std::string &basis, bool input_affine, const py::object &phi,
                                const py::kwargs &kwargs) {
    return NonlinearSys::identify(
        T, step_algorithm<alg::NonlinearIdentify>(alg, algorithm_options(kwargs), "identify"),
        identify_basis(basis, input_affine, phi));
}

/// identification `identify` for Python.
auto aux_nonlinear_sys_dt_identify(const Trajectory &T, const std::string &alg,
                                   const std::string &basis, bool input_affine,
                                   const py::object &phi, std::optional<double> time_step,
                                   const py::kwargs &kwargs) {
    return NonlinearSysDT::identify(
        T, step_algorithm<alg::NonlinearIdentify>(alg, algorithm_options(kwargs), "identify"),
        identify_basis(basis, input_affine, phi), time_step);
}

/// A LinearARX from Python arguments.
auto aux_linear_arx_from_matrices(const py::object &A_bar, const py::object &B_bar,
                                  double time_step) {
    return LinearARX(point_of(A_bar, "A_bar"), point_of(B_bar, "B_bar"), time_step);
}

/// LinearARX `simulate` for Python.
auto aux_linear_arx_simulate(const LinearARX &s, const py::object &y0, double t_final,
                             const py::object &u) {
    return s.simulate(point_of(y0, "y0"), t_final, optional_array(u, "u"));
}

/// LinearARX `general_output_model` for Python.
auto aux_linear_arx_general_output_model(const LinearARX &s, int64_t steps, const py::object &y0,
                                         const py::object &u) {
    return s.general_output_model(steps, optional_array(y0, "y0"), optional_array(u, "u"));
}

/// LinearARX `reach` for Python.
auto aux_linear_arx_reach(const LinearARX &s, const Zonotope &initial_set, double t_final,
                          const std::optional<Zonotope> &input_set,
                          const std::optional<Zonotope> &noise_set, const py::object &input) {
    return s.reach(reach_problem(initial_set, input_set, std::nullopt, noise_set, input, t_final));
}

/// LinearARX `identify` for Python.
auto aux_linear_arx_identify(const Trajectory &T, const std::string &alg, int64_t order,
                             std::optional<double> time_step, const py::kwargs &kwargs) {
    return LinearARX::identify(
        T, step_algorithm<alg::LinearIdentify>(alg, algorithm_options(kwargs), "identify"), order,
        time_step);
}

/// A NonlinearARX from Python arguments.
auto aux_nonlinear_arx_from_function(const py::function &f, int64_t outputs, int64_t inputs,
                                     int64_t order, double time_step) {
    // f(y, u) on the window and the inputs, oldest first
    return NonlinearARX(
        [f](const std::vector<Expr> &y, const std::vector<Expr> &u) {
            return f(y, u).cast<std::vector<Expr>>();
        },
        outputs, inputs, order, time_step);
}

/// NonlinearARX `next_output` for Python.
auto aux_nonlinear_arx_next_output(const NonlinearARX &s, const py::object &window,
                                   const py::object &inputs) {
    return values(s.next_output(point_of(window, "window"), optional_array(inputs, "inputs")));
}

/// NonlinearARX `simulate` for Python.
auto aux_nonlinear_arx_simulate(const NonlinearARX &s, const py::object &y0, double t_final,
                                const py::object &u) {
    return s.simulate(point_of(y0, "y0"), t_final, optional_array(u, "u"));
}

/// NonlinearARX `general_output_model` for Python.
auto aux_nonlinear_arx_general_output_model(const NonlinearARX &s, int64_t steps,
                                            const py::object &y0, const py::object &u) {
    return s.general_output_model(steps, point_of(y0, "y0"), optional_array(u, "u"));
}

/// NonlinearARX `reach` for Python.
auto aux_nonlinear_arx_reach(const NonlinearARX &s, const Zonotope &initial_set, double t_final,
                             const std::optional<Zonotope> &input_set, const py::object &input,
                             const py::kwargs &kwargs) {
    return s.reach(
        reach_problem(initial_set, input_set, std::nullopt, std::nullopt, input, t_final),
        std::get<alg::DiscreteLinearization>(step_algorithm<alg::DiscreteReach>(
            "linearization", algorithm_options(kwargs), "reach")));
}

/// NonlinearARX `identify` for Python.
auto aux_nonlinear_arx_identify(const Trajectory &T, const std::string &alg, int64_t order,
                                const std::string &basis, bool input_affine, const py::object &phi,
                                std::optional<double> time_step, const py::kwargs &kwargs) {
    return NonlinearARX::identify(
        T, step_algorithm<alg::NonlinearIdentify>(alg, algorithm_options(kwargs), "identify"),
        order, identify_basis(basis, input_affine, phi), time_step);
}

/// identification `isconform` for Python.
auto aux_identification_isconform(const LinearARX &s, const Trajectory &test_suite,
                                  const Zonotope &initial_set,
                                  const std::optional<Zonotope> &input_set,
                                  const std::optional<Zonotope> &noise_set, double t_final,
                                  Tol tol) {
    return s.isconform(
        test_suite,
        reach_problem(initial_set, input_set, std::nullopt, noise_set, py::none(), t_final), tol);
}

/// identification `general_output_model` for Python.
auto aux_identification_general_output_model(const NonlinearSysDT &s, int64_t steps,
                                             const py::object &x0, const py::object &u) {
    return s.general_output_model(steps, point_of(x0, "x0"), optional_array(u, "u"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// Identification of nonlinear systems, the ARX models and the conversions.
void bind_identification(py::module_ &m) {
    // Identification ------------------------------------------------------------------------------

    auto nonlinear = py::reinterpret_borrow<py::class_<NonlinearSys>>(py::type::of<NonlinearSys>());
    nonlinear.def_static(
        "identify", &aux_nonlinear_sys_identify, py::arg("trajectories"), py::arg("alg") = "dmd",
        py::arg("basis") = "trig", py::arg("input_affine") = true, py::arg("phi") = py::none(),
        "identify(trajectories, alg='dmd', 'opt', 'sparse' or 'nested', basis='trig', "
        "input_affine=True, phi=None, options): x' = Theta phi(x, u) fit to the states");
    auto discrete =
        py::reinterpret_borrow<py::class_<NonlinearSysDT>>(py::type::of<NonlinearSysDT>());
    discrete.def_static(
        "identify", &aux_nonlinear_sys_dt_identify, py::arg("trajectories"), py::arg("alg") = "dmd",
        py::arg("basis") = "trig", py::arg("input_affine") = true, py::arg("phi") = py::none(),
        py::arg("time_step") = py::none(),
        "identify(trajectories, alg='dmd', 'opt', 'sparse' or 'nested', basis='trig', "
        "input_affine=True, phi=None, time_step=None, options): x+ = Theta phi(x, u)");


    // LinearARX -----------------------------------------------------------------------------------

    py::class_<LinearARX>(m, "LinearARX", docs::LinearARX)
        .def(py::init(&aux_linear_arx_from_matrices), py::arg("A_bar"), py::arg("B_bar"),
             py::arg("time_step"), docs::LinearARX_LinearARX)
        .def_property_readonly(
            "A_bar", [](const LinearARX &s) { return values(s.A_bar()); }, docs::LinearARX_A_bar)
        .def_property_readonly(
            "B_bar", [](const LinearARX &s) { return values(s.B_bar()); }, docs::LinearARX_B_bar)
        .def_property_readonly("time_step", &LinearARX::time_step, docs::LinearARX_time_step)
        .def_property_readonly("order", &LinearARX::order, docs::LinearARX_order)
        .def_property_readonly("output_dim", &LinearARX::output_dim, docs::LinearARX_output_dim)
        .def_property_readonly("input_dim", &LinearARX::input_dim, docs::LinearARX_input_dim)
        .def_property_readonly("dim", &LinearARX::dim, docs::LinearARX_dim)
        .def("simulate", &aux_linear_arx_simulate, py::arg("y0"), py::arg("t_final"),
             py::arg("u") = py::none(), docs::LinearARX_simulate)
        .def("general_output_model", &aux_linear_arx_general_output_model, py::arg("steps"),
             py::arg("y0") = py::none(), py::arg("u") = py::none(),
             docs::LinearARX_general_output_model)
        .def("reach", &aux_linear_arx_reach, py::arg("initial_set"), py::arg("t_final"),
             py::arg("input_set") = py::none(), py::arg("noise_set") = py::none(),
             py::arg("input") = py::none(), docs::LinearARX_reach)
        .def_static("identify", &aux_linear_arx_identify, py::arg("trajectories"),
                    py::arg("alg") = "dmd", py::arg("order") = 2, py::arg("time_step") = py::none(),
                    docs::LinearARX_identify);


    // NonlinearARX --------------------------------------------------------------------------------

    py::class_<NonlinearARX>(m, "NonlinearARX", docs::NonlinearARX)
        .def(py::init(&aux_nonlinear_arx_from_function), py::arg("f"), py::arg("outputs"),
             py::arg("inputs"), py::arg("order"), py::arg("time_step"),
             docs::NonlinearARX_NonlinearARX)
        .def_property_readonly("time_step", &NonlinearARX::time_step, docs::NonlinearARX_time_step)
        .def_property_readonly("order", &NonlinearARX::order, docs::NonlinearARX_order)
        .def_property_readonly("output_dim", &NonlinearARX::output_dim,
                               docs::NonlinearARX_output_dim)
        .def_property_readonly("input_dim", &NonlinearARX::input_dim, docs::NonlinearARX_input_dim)
        .def_property_readonly("dim", &NonlinearARX::dim, docs::NonlinearARX_dim)
        .def("next_output", &aux_nonlinear_arx_next_output, py::arg("window"),
             py::arg("inputs") = py::none(), docs::NonlinearARX_next_output)
        .def("simulate", &aux_nonlinear_arx_simulate, py::arg("y0"), py::arg("t_final"),
             py::arg("u") = py::none(), docs::NonlinearARX_simulate)
        .def("general_output_model", &aux_nonlinear_arx_general_output_model, py::arg("steps"),
             py::arg("y0"), py::arg("u") = py::none(), docs::NonlinearARX_general_output_model)
        .def("reach", &aux_nonlinear_arx_reach, py::arg("initial_set"), py::arg("t_final"),
             py::arg("input_set") = py::none(), py::arg("input") = py::none(),
             docs::NonlinearARX_reach)
        .def("nonlinear_sys_dt", &NonlinearARX::nonlinear_sys_dt,
             docs::NonlinearARX_nonlinear_sys_dt)
        .def_static("identify", &aux_nonlinear_arx_identify, py::arg("trajectories"),
                    py::arg("alg") = "dmd", py::arg("order") = 2, py::arg("basis") = "trig",
                    py::arg("input_affine") = true, py::arg("phi") = py::none(),
                    py::arg("time_step") = py::none(), docs::NonlinearARX_identify);


    // Conformance ---------------------------------------------------------------------------------

    auto linear_arx = py::reinterpret_borrow<py::class_<LinearARX>>(py::type::of<LinearARX>());
    def_conform(linear_arx, "conform(test_suite, initial_set (the window), input_set, noise_set, "
                            "options of LinearSysDT.conform): the conformant sets");
    linear_arx.def("isconform", &aux_identification_isconform, py::arg("test_suite"),
                   py::arg("initial_set"), py::arg("input_set") = py::none(),
                   py::arg("noise_set") = py::none(), py::arg("t_final") = 0.0,
                   py::arg("tol") = py::none(),
                   "Whether every measured output lies in its reachable set (a ConformCheck)");
    auto nonlinear_arx =
        py::reinterpret_borrow<py::class_<NonlinearARX>>(py::type::of<NonlinearARX>());
    def_conform(nonlinear_arx, "conform(test_suite, initial_set (the window), input_set, "
                               "noise_set, options): the conformant sets of the linearizations");
    auto nonlinear_dt =
        py::reinterpret_borrow<py::class_<NonlinearSysDT>>(py::type::of<NonlinearSysDT>());
    nonlinear_dt.def(
        "general_output_model", &aux_identification_general_output_model, py::arg("steps"),
        py::arg("x0"), py::arg("u") = py::none(),
        "The general output model (a GeneralOutputModel) of the system linearized along the run "
        "from x0");
    def_conform(nonlinear_dt, "conform(test_suite, initial_set, input_set, disturbance_set, "
                              "noise_set, options): the conformant sets of the linearizations");
    auto linear = py::reinterpret_borrow<py::class_<LinearSysDT>>(py::type::of<LinearSysDT>());
    linear.def("linear_arx", &LinearSysDT::linear_arx, py::arg("method") = "observer",
               "The equivalent LinearARX of the input [u; w; v]: 'observer' or 'cayley_hamilton'");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
