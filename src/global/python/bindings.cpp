// bindings - the compiled half of the `cora` Python package (`_cora`)
//
// The classes are the C++ classes, with the same names, so code reads the same in both languages
// and a batch lives in the object, not in the call. Python gets properties for what a set is
// (Z.center, Z.generators, Z.dim), operators (+, @, *, &, |, in, unary -), and keyword arguments
// for a problem and its algorithm. A Python subclass of cora.sets.ContSet implements _dim, _center,
// _support_function, ... and then works with the checked entry points, the binary registry
// (register_binary) and plotting; an algorithm registered from Python
// (cora.dynamics.register_algorithm) gets the problem checks of the built-in ones. Errors arrive as
// cora.errors classes, warnings through warnings.warn. The module holds Zonotope, Interval,
// EmptySet, ContSet, LinearSys, NonlinearSys, NeuralNetwork, Expr, ReachSet, Specification,
// VerifyResult, Rng, backend, checks, plus and register_binary. Zonotope takes c (..., n) and G
// (..., n, m), LinearSys A (..., n, n): one set or system, or a batch.
//
// Syntax:
//           X0 = cora.sets.Zonotope(c, G);
//           sys = cora.dynamics.LinearSys(A);
//           R = sys.reach(initial_set=X0, t_final=2.0, alg="standard", time_step=0.1);
//
// See also: convert.h, the C++ headers, which document every method

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   16-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/python/bindings/bindings.h"

using namespace cora;
using namespace cora::python;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat


// ===========================================  MAIN  =========================================== //


PYBIND11_MODULE(_cora, m) {
    m.doc() = "CORA.cpp: set-based computing on Eigen (numpy), and on libtorch (torch) when built "
              "with it";

    bind_rng(m);
#ifdef CORACPP_PYTHON_TORCH
    m.attr("has_torch") = true;
#else
    m.attr("has_torch") = false;
    set_default_backend(
        "eigen"); // the Python package has no torch tensors, whatever the library has
#endif
    bind_errors(m);
    bind_table(m);
    bind_progress(m);
    bind_display(m);
    bind_settings(m);
    bind_linprog(m);
    bind_milinprog(m);
    bind_backend(m);
    bind_tensor_ops(m);
    configure_threads(); // the pools, before torch or numpy start any work
    bind_cont_set(m);
    bind_interval(m);
    bind_empty_set(m);
    bind_fullspace(m);
    bind_zonotope(m);
    bind_con_zonotope(m);
    bind_zono_bundle(m);
    bind_polytope(m);
    bind_polygon(m);
    bind_ellipsoid(m);
    bind_capsule(m);
    bind_poly_zonotope(m);
    bind_con_poly_zono(m);
    bind_spectra_shadow(m);
    bind_mat_exp(m);
    bind_mat_zonotope(m);
    // the operators, the problems and the systems
    bind_operators(m);
    bind_problems(m);
    // the base classes of the systems, before the systems that derive from them
    bind_dynamics(m);
    bind_linear_sys(m);
    bind_krylov_subspace(m);
    bind_nonlinear_sys(m);
    bind_nonlinear_sys_dt(m);
    bind_conformance(m);
    bind_identification(m);
    bind_level_set(m);
    bind_taylm(m);
    bind_zoo(m);
    bind_prob_zonotope(m);
    bind_nonlin_das_sys(m);
    bind_lin_param_sys(m);
    bind_lin_prob_sys(m);
    bind_nonlin_param_sys(m);
    // the VNN-LIB reader and the networks
    bind_vnnlib(m);
    bind_neural_network(m);
    bind_train(m);
#ifdef CORACPP_PYTHON_TORCH // NOLINT(backend): reinforcement learning needs torch tensors
    bind_rl(m);
#endif
    bind_verify(m);
    bind_verify_strategies(m);
    bind_methods(m);
    bind_plot(m);
    // the specifications, their logics and signals
    bind_specification(m);
    bind_stl_interval(m);
    bind_signals(m);
    bind_atomic_proposition(m);
    bind_stl(m);
    bind_analyzers(m);
    bind_hybrid(m);
    bind_partition(m);
    bind_road(m);
    bind_markov_chain(m);
    bind_traffic(m);
    bind_spaceex(m);
    // the oracle and the other modules
    bind_lean(m);
    bind_help(m);
    bind_mcp(m);
    bind_algorithms(m);
}


// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
