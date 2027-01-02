// priv - the private functions of linear_sys_dt: signals, the setup of conformance, the algorithms
//
// Not for callers of the class: simulate, general_output_model, conform, isconform and identify use
// them. Conformance works on the augmented system of priv_conform_setup, whose input is [u; w; v]
// (CORA's augment_u_with_w and augment_u_with_v): B' = [B E 0], D' = [D 0 F], and U' = U x W x V.
//
// Syntax:
//           Tensor u = priv_signal(u, M, K, m, "u");
//           std::optional<Tensor> u = priv_simulation_input(problem, time_step);
//           ConformSetup s = priv_conform_setup(sys, suite, problem);
//
// See also: linear_sys_dt.h

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA.cpp only: the declarations of the private functions of linear_sys_dt.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/conform.h"
#include "cora/dynamics/dynamics/algorithms/conform_white.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/isconform_brute_force.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {
// Signals and Steps -------------------------------------------------------------------------------

/// A signal of M runs over `length` time points of `dim` components (M, length, dim), from one
/// vector, one per time point (length, dim), or one per run and time point.
Tensor priv_signal(const Tensor &a, int64_t M, int64_t length, int64_t dim, const char *what);

/// The input of a SimulationProblem as the signal a discrete-time simulate reads: one vector, (K,
/// m) or (M, K, m); none without an input. time_step gives the K of a constant input per run.
std::optional<Tensor> priv_simulation_input(const SimulationProblem &problem, double time_step);

/// The number of steps of t_final, a multiple of the sampling time (op names the operation).
int64_t priv_steps(const LinearSysDT &sys, double t_final);
/// The same for the sampling time dt.
int64_t priv_steps(double dt, double t_final);


// The Data of Conformance -------------------------------------------------------------------------

/// The sizes of a system in conformance: n states (the window of an ARX model), p outputs, m
/// inputs, and the r disturbances and s noises its W and V enter with (0: not given).
struct ConformDims {
    int64_t n = 0, p = 0, m = 0, r = 0, s = 0;
    double time_step = 0;
};

/// What conform and isconform share: R0, U' = U x W x V (CORA's augment_u_with_w and
/// augment_u_with_v), the parts m, r, s of the inputs, the nominal initial states x0 (M, n) and
/// inputs u (M, K, m + r + s), the outputs y (M, S, K, p) and the number K of time points.
struct ConformSuite {
    sets::Zonotope X0;
    std::optional<sets::Zonotope> U = std::nullopt;
    int64_t m = 0, r = 0, s = 0;
    Tensor x0 = {}, u = {}, y = {};
    int64_t K = 0;
};

/// The suite of a conformance problem (CORA's aux_preprocessTestSuite); x0 replaces the initial
/// states of the test cases (the first window of an ARX model).
ConformSuite priv_conform_suite(const Trajectory &suite, const ReachProblem<> &problem,
                                const ConformDims &dims, const Tensor &like,
                                const std::optional<Tensor> &x0 = std::nullopt);

/// The suite and the augmented linear system x+ = A x + [B E 0] u', y = C x + [D 0 F] u'.
struct ConformSetup : ConformSuite {
    LinearSysDT sys;
};

/// The setup of a linear system (CORA's aux_updateSys).
ConformSetup priv_conform_setup(const LinearSysDT &sys, const Trajectory &suite,
                                const ReachProblem<> &problem);

/// What the program needs (CORA's p_GO, union_y_a): the generators G (Mg, K, p, eta_x + K eta_u),
/// Mg = 1 (shared) or M; the maps Q (Mg, K, p, n + m') of the center moves (none: they stay); the
/// deviations y - y_nom (M, S, K, p) and the nominal outputs (M, K, p).
struct ConformData {
    Tensor G;
    std::optional<Tensor> Q = std::nullopt;
    Tensor deviations, nominal;
    int64_t eta_x = 0, eta_u = 0;
};

/// The data from the general output matrices C (Mg, K, p, n) and D (Mg, K, K, p, m') at the centers
/// of the sets and the nominal outputs y_nom (M, K, p); `moves`: the centers may move (linear
/// systems).
ConformData priv_conform_data(const ConformSuite &s, const Tensor &C,
                              const std::optional<Tensor> &D, const Tensor &y_nom, bool moves);

/// The data of a linear system at the centers of its sets.
ConformData priv_conform_data(const ConformSetup &s);


// The Program -------------------------------------------------------------------------------------

/// The solution of the program: feasibility, the cost (with the gradient of the optimal value on
/// torch where the program gives one), the factors alpha (n_a), the moves dc and the outliers.
struct ConformSolution {
    bool feasible = false;
    Tensor cost, alpha, dc;
    std::vector<int64_t> outliers;
};

/// CORA's priv_conform_white with priv_conform_whiteCon, its outliers and its recursion.
ConformSolution priv_conform_program(const ConformData &data, const alg::ConformWhite &alg);

/// One program of the strategies: the test cases whose measurements must lie in the sets
/// (`constrained`, M), those whose sets the cost counts (`costed`, Mg), the least alpha (none:
/// a_min), extra rows A alpha <= b (R, n_a; the recursion), and the cost of earlier batches.
struct ConformRun {
    std::vector<char> constrained, costed;
    std::optional<std::vector<double>> lb = std::nullopt;
    std::vector<double> A = {}, b = {};
    std::optional<Tensor> earlier_cost = std::nullopt;
};

/// What one program gives: the solution, its value, the test cases on the boundary of the sets
/// (their removal may lower the cost), the "half" rows on alpha (R, n_a) and their bounds without
/// the robustness (without center moves), and the cost of every alpha ("interval").
struct ConformSolved {
    ConformSolution solution;
    double fval = 0;
    std::vector<int64_t> active;
    std::vector<double> A, b;
    Tensor cost;
};

/// The program of one run; `gradient`: the cost carries the gradient of the optimal value.
ConformSolved priv_conform_solve(const ConformData &data, const alg::ConformWhite &alg,
                                 const ConformRun &run, bool gradient);

/// The at most num_outliers test cases that "MILP" leaves out: those that give the least cost.
std::vector<int64_t> priv_conform_milp_outliers(const ConformData &data,
                                                const alg::ConformWhite &alg,
                                                const ConformRun &run);


// The Results -------------------------------------------------------------------------------------

/// The conformant sets from the factors and the moves: R0, then U, W and V from the parts of U'.
ConformResult priv_conform_result(const ReachProblem<> &problem, const ConformSuite &s,
                                  const ConformData &data, const ConformSolution &solution);

/// The general output models of all test cases, stacked: the coefficients C of the initial state, D
/// of the inputs (and the noise), and the nominal outputs y.
struct ConformModels {
    Tensor C, y;
    std::optional<Tensor> D;
};

/// The general output models of the test cases stacked: C and y of every case, D of the cases that
/// have one.
ConformModels priv_conform_stack(const std::vector<Tensor> &Cs, const std::vector<Tensor> &Ds,
                                 const std::vector<Tensor> &ys);

/// The conformance result from the general output models of the test cases, by the white-noise
/// algorithm.
ConformResult priv_conform_models_result(const ReachProblem<> &problem, const ConformSuite &s,
                                         const ConformModels &models, const alg::Conform &alg);

/// The flags (N) of the points (N, d) in Z; rows with a NaN count as inside.
Tensor priv_conform_contains(const sets::Zonotope &Z, const Tensor &points, Tol tol);

/// The flags (M, S, K) of the measurements inside their output set (NaN measurements inside).
Tensor priv_conform_inside(const ConformData &data, Tol tol);

/// The factors of the sets that the solver finds for each measurement (M S K), none where it finds
/// none (priv_conform_proved.cpp).
using ConformFactors = std::vector<std::optional<std::vector<double>>>;
ConformFactors priv_conform_factors(const ConformSetup &setup, const ConformData &data);

/// The flags (M, S, K) of the measurements that such factors prove, in exact arithmetic; NaN
/// measurements count as proved.
Tensor priv_conform_proved(const ConformSetup &setup, const ConformData &data, double tol);

/// isconform by the reachable output sets of every test case (alg::IsconformBruteForce).
ConformCheck priv_isconform_brute_force(const LinearSysDT &sys, const Trajectory &suite,
                                        const ReachProblem<> &problem,
                                        const alg::IsconformBruteForce &alg, Tol tol);

/// The general output model of the linearizations x(k+1) ~ A_k x(k) + B_k u(k), y(k) ~ C_k x(k) +
/// D_k u(k) along a run: A (K, n, n), B (K, n, m), C (K, p, n), D (K, p, m) give C_k A_(k-1)..A_0
/// and D (K, K, p, m) as LinearSysDT::general_output_model.
GeneralOutputModel priv_general_output_time_varying(const Tensor &A, const std::optional<Tensor> &B,
                                                    const Tensor &C,
                                                    const std::optional<Tensor> &D);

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


// The set-based observers ------------------------------------------------------------------------

/// One step of a system linearized at an estimate: x+ = A x + drift + w + e with e in error.
struct ObserveStep {
    Tensor A, drift;
    std::optional<sets::Zonotope> error = std::nullopt;
};

/// The data every observer reads, from the system and the problem: the measurements with the
/// known parts of the output removed, the known part of each step, and the sets in the state and
/// output space.
struct ObserveData {
    Tensor A;                   ///< the state matrix (n, n)
    Tensor C;                   ///< the output matrix (p, n)
    std::vector<Tensor> y;      ///< y(k) - D u(k) - k (p), k = 0, ..., K-1
    std::vector<Tensor> drift;  ///< B u(k) + c (n), k = 0, ..., K-2
    sets::Set X0;               ///< the initial set (n)
    std::optional<sets::Set> W; ///< E W (n); none: no disturbance
    std::optional<sets::Set> V; ///< F V (p); none: no noise
    /// A nonlinear system: the set predicted from R at step k (without W), and its linearization
    /// there; both empty for the linear system of A and drift.
    std::function<sets::Zonotope(const sets::Zonotope &, std::size_t)> predict = {};
    std::function<ObserveStep(const sets::Zonotope &, std::size_t)> linearize = {};
};
ObserveData priv_observe_data(const LinearSysDT &sys, const ObserveProblem &problem);

/// The zonotope of a set of the data (an observer needs one); none: the point 0 of dimension dim.
sets::Zonotope priv_observe_zonotope(const std::optional<sets::Set> &S, const Tensor &like,
                                     int64_t dim, const char *what);

/// The generators of that zonotope, one per column (dim, m), at least one (a zero one).
Tensor priv_observe_columns(const std::optional<sets::Set> &S, const Tensor &like, int64_t dim,
                            const char *what);

/// The ellipsoid of a set of the data, which the ellipsoidal observers need.
sets::Ellipsoid priv_observe_ellipsoid(const std::optional<sets::Set> &S, const char *what);

/// The estimates of the strip-based observers FRad-A, FRad-B, VolMin-B and PRad-A to PRad-D.
std::vector<sets::Set> priv_observe_strip(const ObserveData &d, const alg::LinearObserve &alg);

/// The estimates of ROPO, parallelotopes.
std::vector<sets::Set> priv_observe_ropo(const ObserveData &d, const std::string &technique);

/// The smoothed points of Rauch, Tung and Striebel.
std::vector<sets::Set> priv_observe_rauch_tung_striebel(const ObserveData &d);

/// The estimates of the observers without intersection: FRad-C, PRad-E and Nom-G.
std::vector<sets::Set> priv_observe_intersection_free(const ObserveData &d,
                                                      const std::optional<Tensor> &gain,
                                                      int zonotope_order);

/// The estimates of the interval observer Hinf-G with the gain L.
std::vector<sets::Set> priv_observe_interval(const ObserveData &d, const Tensor &L);

/// The estimates of the constrained-zonotope observers CZN-A (exact) and CZN-B (gain).
std::vector<sets::Set> priv_observe_czn(const ObserveData &d, bool exact, int zonotope_order);

/// The estimates of the ellipsoidal observers ESO-A (Gollamudi) and ESO-B (Liu).
std::vector<sets::Set> priv_observe_eso(const ObserveData &d, bool liu);

/// The estimates of ESO-C and, with the covariance of the noise, of ESO-D; no gain: computed.
std::vector<sets::Set> priv_observe_eso_interval(const ObserveData &d, bool noise,
                                                 const std::optional<Tensor> &gain);

/// The observers whose gain has the least P-radius for all outputs at once: PRad-B to PRad-E.
enum class PRadRule {
    b, ///< one weight of |w|^2 and |v|^2
    c, ///< a weight per generator
    d, ///< one weight of all generators
    e, ///< as b, without a cut
};

/// The gain (n, p) of PRad-B to PRad-E, of least P-radius.
Tensor priv_observe_gain_p_rad(const ObserveData &d, PRadRule rule);

/// The gain (n, p) of PRad-A, column i for output i alone.
Tensor priv_observe_gain_p_rad_a(const ObserveData &d);

/// A gain L (n, p) with the matrix P and the least g of the amplification of the disturbances.
struct Amplification {
    Tensor L, P;
    double g;
};

/// The least g with V(e+) - V(e) <= -e'Q e + g (|b|^2 + |c|^2) for V(e) = e'P e and the error
/// e+ = (A - L C) e + E b - L F c, for the gain L or the best one.
Amplification priv_least_amplification(const Tensor &A, const Tensor &C, const Tensor &E,
                                       const Tensor &F, const Tensor &Q,
                                       const std::optional<Tensor> &L);

/// The gain (n, p) of Nom-G: the analytic center of V(e+) <= V(e) without disturbances.
Tensor priv_observe_gain_nom_g(const ObserveData &d);

/// The gain (n, p) of Hinf-G, of least amplification for Q = I.
Tensor priv_observe_gain_h_inf_g(const ObserveData &d);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
