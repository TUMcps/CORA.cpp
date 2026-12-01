// bind_identification - the Python binding of identification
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

/// The GO model as a dict: A, B, C, D, the nominal run x, y and the error maps E, F (or None).
py::dict go_dict(const GOModel &G) {
    const auto maybe = [](const Tensor &t) {
        return optional_values(t.defined() ? std::optional<Tensor>(t) : std::nullopt);
    };
    py::dict out;
    out["A"] = maybe(G.A);
    out["B"] = maybe(G.B);
    out["C"] = maybe(G.C);
    out["D"] = maybe(G.D);
    // the nominal run and the maps of the linearization errors
    out["x"] = optional_values(G.x);
    out["y"] = optional_values(G.y);
    out["E"] = optional_values(G.E);
    out["F"] = optional_values(G.F);
    return out;
}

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
    for (const auto &item : kwargs) options[item.first] = item.second;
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
                discrete_problem(initial_set, input_set, disturbance_set, noise_set, py::none(),
                                 t_final),
                step_algorithm<alg::Conform>(alg, algorithm_options(kwargs), "conform"));
        },
        py::arg("test_suite"), py::arg("initial_set"), py::arg("input_set") = py::none(),
        py::arg("disturbance_set") = py::none(), py::arg("noise_set") = py::none(),
        py::arg("t_final") = 0.0, py::arg("alg") = "white", doc);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// Identification of nonlinear systems, the ARX models and the conversions.
void bind_identification(py::module_ &m) {
    // identify of the nonlinear systems, added to their classes
    auto nonlinear = py::reinterpret_borrow<py::class_<NonlinearSys>>(py::type::of<NonlinearSys>());
    nonlinear.def_static(
        "identify",
        [](const Trajectory &T, const std::string &alg, const std::string &basis, bool input_affine,
           const py::object &phi, const py::kwargs &kwargs) {
            return NonlinearSys::identify(
                T,
                step_algorithm<alg::NonlinearIdentify>(alg, algorithm_options(kwargs), "identify"),
                identify_basis(basis, input_affine, phi));
        },
        py::arg("trajectories"), py::arg("alg") = "dmd", py::arg("basis") = "trig",
        py::arg("input_affine") = true, py::arg("phi") = py::none(),
        "identify(trajectories, alg='dmd', 'opt', 'sparse' or 'nested', basis='trig', "
        "input_affine=True, phi=None, options): x' = Theta phi(x, u) fit to the states");
    // and of the discrete-time ones, with the sampling time
    auto discrete =
        py::reinterpret_borrow<py::class_<NonlinearSysDT>>(py::type::of<NonlinearSysDT>());
    discrete.def_static(
        "identify",
        [](const Trajectory &T, const std::string &alg, const std::string &basis, bool input_affine,
           const py::object &phi, std::optional<double> time_step, const py::kwargs &kwargs) {
            return NonlinearSysDT::identify(
                T,
                step_algorithm<alg::NonlinearIdentify>(alg, algorithm_options(kwargs), "identify"),
                identify_basis(basis, input_affine, phi), time_step);
        },
        py::arg("trajectories"), py::arg("alg") = "dmd", py::arg("basis") = "trig",
        py::arg("input_affine") = true, py::arg("phi") = py::none(),
        py::arg("time_step") = py::none(),
        "identify(trajectories, alg='dmd', 'opt', 'sparse' or 'nested', basis='trig', "
        "input_affine=True, phi=None, time_step=None, options): x+ = Theta phi(x, u)");
    // the linear ARX model
    py::class_<LinearARX>(m, "LinearARX",
                          "The linear ARX model y(k) = sum A_i y(k-i) + sum B_i u(k-i).")
        .def(py::init([](const py::object &A_bar, const py::object &B_bar, double time_step) {
                 return LinearARX(point_of(A_bar, "A_bar"), point_of(B_bar, "B_bar"), time_step);
             }),
             py::arg("A_bar"), py::arg("B_bar"), py::arg("time_step"),
             "A_bar (p, q, q), B_bar (p + 1, q, m) and the sampling time")
        .def_property_readonly(
            "A_bar", [](const LinearARX &s) { return values(s.A_bar()); }, "A_1..A_p (p, q, q)")
        .def_property_readonly(
            "B_bar", [](const LinearARX &s) { return values(s.B_bar()); }, "B_0..B_p (p + 1, q, m)")
        // the sampling time and the dimensions
        .def_property_readonly("time_step", &LinearARX::time_step, "the sampling time")
        .def_property_readonly("order", &LinearARX::order, "the order p")
        .def_property_readonly("output_dim", &LinearARX::output_dim, "the outputs q")
        .def_property_readonly("input_dim", &LinearARX::input_dim, "the inputs m")
        .def_property_readonly("dim", &LinearARX::dim, "p q, the window of outputs")
        .def(
            "simulate",
            [](const LinearARX &s, const py::object &y0, double t_final, const py::object &u) {
                return s.simulate(point_of(y0, "y0"), t_final, optional_array(u, "u"));
            },
            py::arg("y0"), py::arg("t_final"), py::arg("u") = py::none(),
            "Runs from the first p outputs y0 (M, p, q): a Trajectory with u and y")
        // the GO model and the reachable outputs
        .def(
            "compute_go",
            [](const LinearARX &s, int64_t steps, const py::object &y0, const py::object &u) {
                return go_dict(
                    s.compute_go(steps, optional_array(y0, "y0"), optional_array(u, "u")));
            },
            py::arg("steps"), py::arg("y0") = py::none(), py::arg("u") = py::none(),
            "The GO matrices A, B, C, D and the nominal outputs y as a dict")
        .def(
            "reach",
            [](const LinearARX &s, const Zonotope &initial_set, double t_final,
               const std::optional<Zonotope> &input_set, const std::optional<Zonotope> &noise_set,
               const py::object &input) {
                return s.reach(discrete_problem(initial_set, input_set, std::nullopt, noise_set,
                                                input, t_final));
            },
            py::arg("initial_set"), py::arg("t_final"), py::arg("input_set") = py::none(),
            py::arg("noise_set") = py::none(), py::arg("input") = py::none(),
            "The exact output sets from the window initial_set of the first p outputs")
        // identification, a static method
        .def_static(
            "identify",
            [](const Trajectory &T, const std::string &alg, int64_t order,
               std::optional<double> time_step, const py::kwargs &kwargs) {
                return LinearARX::identify(
                    T,
                    step_algorithm<alg::LinearIdentify>(alg, algorithm_options(kwargs), "identify"),
                    order, time_step);
            },
            py::arg("trajectories"), py::arg("alg") = "dmd", py::arg("order") = 2,
            py::arg("time_step") = py::none(),
            "identify(trajectories, alg='dmd' or 'opt', order=2, time_step=None, "
            "max_iterations=100): the model fit to the outputs");
    // the nonlinear ARX model
    py::class_<NonlinearARX>(m, "NonlinearARX",
                             "The nonlinear ARX model y(k) = f(y(k-p..k-1), u(k-p..k)).")
        .def(
            py::init([](const py::function &f, int64_t outputs, int64_t inputs, int64_t order,
                        double time_step) {
                // f(y, u) on the window and the inputs, oldest first
                return NonlinearARX(
                    [f](const std::vector<Expr> &y, const std::vector<Expr> &u) {
                        return f(y, u).cast<std::vector<Expr>>();
                    },
                    outputs, inputs, order, time_step);
            }),
            py::arg("f"), py::arg("outputs"), py::arg("inputs"), py::arg("order"),
            py::arg("time_step"),
            "f(y, u): y the window of the p past outputs, u the p + 1 latest inputs (oldest first)")
        .def_property_readonly("time_step", &NonlinearARX::time_step, "the sampling time")
        .def_property_readonly("order", &NonlinearARX::order, "the order p")
        .def_property_readonly("output_dim", &NonlinearARX::output_dim, "the outputs q")
        .def_property_readonly("input_dim", &NonlinearARX::input_dim, "the inputs m")
        .def_property_readonly("dim", &NonlinearARX::dim, "p q, the window of outputs")
        // the equation at points, runs and the GO model
        .def(
            "next_output",
            [](const NonlinearARX &s, const py::object &window, const py::object &inputs) {
                return values(
                    s.next_output(point_of(window, "window"), optional_array(inputs, "inputs")));
            },
            py::arg("window"), py::arg("inputs") = py::none(),
            "f at the rows of windows (N, p q) and inputs (N, (p + 1) m)")
        // runs from the first outputs
        .def(
            "simulate",
            [](const NonlinearARX &s, const py::object &y0, double t_final, const py::object &u) {
                return s.simulate(point_of(y0, "y0"), t_final, optional_array(u, "u"));
            },
            py::arg("y0"), py::arg("t_final"), py::arg("u") = py::none(),
            "Runs from the first p outputs y0 (M, p, q): a Trajectory with u and y")
        .def(
            "compute_go",
            [](const NonlinearARX &s, int64_t steps, const py::object &y0, const py::object &u) {
                return go_dict(s.compute_go(steps, point_of(y0, "y0"), optional_array(u, "u")));
            },
            py::arg("steps"), py::arg("y0"), py::arg("u") = py::none(),
            "The GO matrices of the model linearized along the run, with E and F, as a dict")
        // the reachable outputs and the state-space form
        .def(
            "reach",
            [](const NonlinearARX &s, const Zonotope &initial_set, double t_final,
               const std::optional<Zonotope> &input_set, const py::object &input,
               const py::kwargs &kwargs) {
                return s.reach(
                    discrete_problem(initial_set, input_set, std::nullopt, std::nullopt, input,
                                     t_final),
                    std::get<alg::DiscreteLinearization>(step_algorithm<alg::DiscreteReach>(
                        "linearization", algorithm_options(kwargs), "reach")));
            },
            py::arg("initial_set"), py::arg("t_final"), py::arg("input_set") = py::none(),
            py::arg("input") = py::none(),
            "The output sets from the window initial_set (options of NonlinearSysDT.post)")
        .def("nonlinear_sys_dt", &NonlinearARX::nonlinear_sys_dt,
             "The model as a NonlinearSysDT of the window and the p + 1 latest inputs")
        // identification, a static method
        .def_static(
            "identify",
            [](const Trajectory &T, const std::string &alg, int64_t order, const std::string &basis,
               bool input_affine, const py::object &phi, std::optional<double> time_step,
               const py::kwargs &kwargs) {
                return NonlinearARX::identify(T,
                                              step_algorithm<alg::NonlinearIdentify>(
                                                  alg, algorithm_options(kwargs), "identify"),
                                              order, identify_basis(basis, input_affine, phi),
                                              time_step);
            },
            py::arg("trajectories"), py::arg("alg") = "dmd", py::arg("order") = 2,
            py::arg("basis") = "trig", py::arg("input_affine") = true, py::arg("phi") = py::none(),
            py::arg("time_step") = py::none(),
            "identify(trajectories, alg, order=2, basis='trig', input_affine=True, phi=None, "
            "time_step=None, options): y(k) = Theta phi(window, inputs)");
    // conformance of the ARX models and of the nonlinear discrete-time system
    auto linear_arx = py::reinterpret_borrow<py::class_<LinearARX>>(py::type::of<LinearARX>());
    def_conform(linear_arx, "conform(test_suite, initial_set (the window), input_set, noise_set, "
                            "options of LinearSysDT.conform): the conformant sets");
    // the check of the sets of a problem
    linear_arx.def(
        "isconform",
        [](const LinearARX &s, const Trajectory &test_suite, const Zonotope &initial_set,
           const std::optional<Zonotope> &input_set, const std::optional<Zonotope> &noise_set,
           double t_final, Tol tol) {
            return s.isconform(test_suite,
                               discrete_problem(initial_set, input_set, std::nullopt, noise_set,
                                                py::none(), t_final),
                               tol);
        },
        py::arg("test_suite"), py::arg("initial_set"), py::arg("input_set") = py::none(),
        py::arg("noise_set") = py::none(), py::arg("t_final") = 0.0, py::arg("tol") = py::none(),
        "Whether every measured output lies in its reachable set (a ConformCheck)");
    // the nonlinear ARX model and the nonlinear discrete-time system
    auto nonlinear_arx =
        py::reinterpret_borrow<py::class_<NonlinearARX>>(py::type::of<NonlinearARX>());
    def_conform(nonlinear_arx, "conform(test_suite, initial_set (the window), input_set, "
                               "noise_set, options): the conformant sets of the linearizations");
    auto nonlinear_dt =
        py::reinterpret_borrow<py::class_<NonlinearSysDT>>(py::type::of<NonlinearSysDT>());
    nonlinear_dt.def(
        "compute_go",
        [](const NonlinearSysDT &s, int64_t steps, const py::object &x0, const py::object &u) {
            return go_dict(s.compute_go(steps, point_of(x0, "x0"), optional_array(u, "u")));
        },
        py::arg("steps"), py::arg("x0"), py::arg("u") = py::none(),
        "The GO matrices of the system linearized along the run from x0, as a dict");
    def_conform(nonlinear_dt, "conform(test_suite, initial_set, input_set, disturbance_set, "
                              "noise_set, options): the conformant sets of the linearizations");
    // the ARX model of a state-space system
    auto linear = py::reinterpret_borrow<py::class_<LinearSysDT>>(py::type::of<LinearSysDT>());
    linear.def("linear_arx", &LinearSysDT::linear_arx, py::arg("method") = "observer",
               "The equivalent LinearARX of the input [u; w; v]: 'observer' or 'cayley_hamilton'");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
