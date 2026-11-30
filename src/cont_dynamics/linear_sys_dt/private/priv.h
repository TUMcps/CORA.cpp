// priv - the private functions of linear_sys_dt: signals, the setup of conformance, the algorithms
//
// Not for callers of the class: simulate, compute_go, conform, isconform and identify use them.
// Conformance works on the augmented system of priv_conform_setup, whose input is [u; w; v] (CORA's
// augment_u_with_w and augment_u_with_v): B' = [B E 0], D' = [D 0 F], and U' = U x W x V.
//
// Syntax:   Tensor u = priv_signal(u, M, K, m, "u");
//           ConformSetup s = priv_conform_setup(sys, suite, problem);
// See also: linear_sys_dt.h
//
// CORA.cpp only: the declarations of the private functions of linear_sys_dt.
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"

#include <functional>
#include <optional>
#include <vector>

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora {

/// A signal of M runs over `length` time points of `dim` components (M, length, dim), from one
/// vector, one per time point (length, dim), or one per run and time point.
Tensor priv_signal(const Tensor &a, int64_t M, int64_t length, int64_t dim, const char *what);

/// The number of steps of t_final, a multiple of the sampling time (op names the operation).
int64_t priv_steps(const LinearSysDT &sys, double t_final, const char *op);
/// The same for the sampling time dt.
int64_t priv_steps(double dt, double t_final, const char *op);

/// What conform and isconform share: the augmented system, R0, U' = U x W x V and the sizes of its
/// parts, the nominal initial states x0 (M, n) and inputs u (M, K, m'), the outputs y (M, S, K, p)
/// and the number K of time points.
struct ConformSetup {
    LinearSysDT sys;
    Zonotope X0;
    std::optional<Zonotope> U = std::nullopt;
    int64_t m = 0, r = 0, s = 0;
    Tensor x0 = {}, u = {}, y = {};
    int64_t K = 0;
};

/// The setup of the conformance problem (CORA's aux_updateSys and aux_preprocessTestSuite).
ConformSetup priv_conform_setup(const LinearSysDT &sys, const Trajectory &suite,
                                const DiscreteProblem &problem, const char *op);

/// The generators of the output sets at every time point (K, p, g) with g = eta_X0 + K eta_U (the
/// columns of the inputs after step k are zero), the matrices Q_c (K, p, n + m') of the centers,
/// and the deviations y - y_nom (M, S, K, p) from the nominal outputs of the given centers.
struct OutputGenerators {
    Tensor G, Q, deviations;
    int64_t eta_x = 0, eta_u = 0;
};
OutputGenerators priv_output_generators(const ConformSetup &setup);

/// CORA's priv_conform_white with priv_conform_whiteCon for linear systems.
ConformResult priv_conform_white(const LinearSysDT &sys, const ConformSetup &setup,
                                 const DiscreteProblem &problem, const alg::ConformWhite &alg);

/// The candidates [A c B] of every rank of the dynamic mode decomposition of next = M [x; 1; u]
/// (CORA's aux_dynamicModeDecomposition), (R, n, n + 1 + m), rows of x, next and u as data.
Tensor priv_dmd_candidates(const Tensor &x, const Tensor &next, const Tensor &u);

/// The same for any regressors: the candidates M (R, n, q) of next = M z, rows z (N, q) and next
/// (N, n), one per singular value above zero.
Tensor priv_dmd_candidates_of(const Tensor &z, const Tensor &next);

/// The mean squared error of the runs of the discrete-time candidates M (R, n, n + 1 + m) against
/// the states of the trajectories (CORA's computeError), one per candidate (R).
Tensor priv_simulation_error(const Tensor &M, const Trajectory &trajectories);

/// The matrices [A c B] (n, n + 1 + m) that minimize the squared simulation error from M0, by
/// Levenberg-Marquardt; `discretize` maps them to the discrete-time ones and their Jacobian.
struct Discretized {
    Tensor M;          ///< the discrete-time [A c B] (n, q)
    Tensor derivative; ///< its derivatives (n q, n, q) by the entries of the parameters
};
Tensor priv_simulation_fit(const Tensor &M0, const Trajectory &trajectories, int max_iterations,
                           const std::function<Discretized(const Tensor &)> &discretize);

/// The parameters theta (of any shape, P entries) that minimize |r(theta)|^2 from theta0, by
/// Levenberg-Marquardt; residuals(theta, J) returns r (N) and, if J is given, its Jacobian (N, P).
Tensor priv_levenberg_marquardt(const Tensor &theta0, int max_iterations,
                                const std::function<Tensor(const Tensor &, Tensor *)> &residuals);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
