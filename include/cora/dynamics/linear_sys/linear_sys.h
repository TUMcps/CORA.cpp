// linear_sys - the class of linear systems
//
//           x' = A x + B u + c + E w,   y = C x + D u + k + F v
//
// Every term but A is optional: the offsets c and k are zero, C is the identity, and without B, D,
// E and F there is no input, no disturbance and no noise. A is a matrix (..., n, n); leading
// dimensions batch systems, and an operation that does not support a batch of matrices raises
// Error::not_supported. The others are single matrices. A may be sparse (SparseMatrix): alg::Krylov
// uses its products, every other operation its dense form. An operation takes the problem (the sets
// U of u, W of w and V of v, and the horizon) and the algorithm (its options) apart. Raises
// Error::wrong_input_in_constructor if A is not square or a term does not fit it.
//
// Syntax:
//           LinearSys sys(A);
//           LinearSys sys(A, B);
//           LinearSys sys(A, B, C);
//           LinearSys sys(A, B, c, C);
//           LinearSys sys(A, B, c, C, D, k, E, F);
//           LinearSys sys(A_sparse, B);
//           LinearSys sys(A_sparse, B, C);
//           LinearSys sys(A_sparse, B, c, C, D, k, E, F);
//
// Inputs:
//           A - state matrix (..., n, n); a batch of matrices is a batch of systems
//           A_sparse - state matrix as a SparseMatrix (n, n), which needs B
//           B - input matrix (n, m); optional, default: no input of the state
//           c - offset of the state (n), or a column (n, 1); optional, default: zero
//           C - output matrix (p, n); optional, default: the identity
//           D - feedthrough matrix (p, m); optional, default: zero
//           k - offset of the output (p), or a column (p, 1); optional, default: zero
//           E - disturbance matrix (n, r); optional, default: no disturbance
//           F - noise matrix (p, s); optional, default: no noise
//
// Outputs:
//           sys - the system; an absent term stays absent and the operations read it as stated
//             above
//
// See also: cora/dynamics/algorithms.h, cora/dynamics/dynamics/cont_dynamics.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   27-December-2026
// Reviewed:      01-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSys/linearSys.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/algorithms/linear_identify.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/decomposition.h"
#include "cora/dynamics/linear_sys/algorithms/from_start.h"
#include "cora/dynamics/linear_sys/algorithms/krylov.h"
#include "cora/dynamics/linear_sys/algorithms/linear_backward.h"
#include "cora/dynamics/linear_sys/algorithms/linear_reach.h"
#include "cora/dynamics/linear_sys/algorithms/linear_simulate.h"
#include "cora/dynamics/linear_sys/algorithms/linear_verify.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/algorithms/wrapping_free.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/display.h"
#include "cora/global/options_by_name.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"

#include <concepts>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace cora::dynamics {
// Results -----------------------------------------------------------------------------------------

/// A trajectory that violates a specification: the state at time 0 and the time it is violated.
struct Falsification {
    /// The initial state c + G b of the counterexample, rounded: in a box it lies in the set, in
    /// another zonotope it may lie ulps outside of it.
    Tensor x0;
    /// The time at which the counterexample violates the specification; of "stl_kochdumper" the
    /// end of the run that violates the formula.
    double time;
    /// The input of the run, piecewise constant: one row (m) per step of VerifyResult::time_step
    /// ("stl_kochdumper"); none: no input.
    std::optional<Tensor> input = std::nullopt;
};

/// The loop of verify that decided.
enum class VerifyLoop {
    /// The loop whose "verified" CORALean proves: a certificate on the lean backend only, on the
    /// others the same computation with their rounding.
    certified,
};

/// The outcome of verify.
struct VerifyResult {
    /// Whether the specification holds for every reachable state.
    bool verified = false;
    double computation_time = 0; ///< seconds spent
    int iterations = 0;          ///< passes of the adaptive loop
    double time_step = 0;        ///< the step size of the last pass
    int num_steps = 0;           ///< the number of steps of the last pass
    /// A counterexample, if the specification was violated.
    std::optional<Falsification> falsification;
    /// The loop that decided; none if nothing was decided, or by an algorithm of one's own. A
    /// "falsified" rests on its counterexample, whatever the loop.
    std::optional<VerifyLoop> decided_by;

    /// The fields: what display, to_json and print show (display.h).
    Record record() const;
};

/// Prints the block of the result, plain off a terminal.
std::ostream &operator<<(std::ostream &out, const VerifyResult &res);

/// What the input u(t) in U adds over one step, and the curvature of the input. With U = c + U0
/// (U0 centered): the constant part is B c and the time-varying part B U0.
struct InputSolution {
    sets::Zonotope PU;     ///< time-varying solution at t = time_step, centered at the origin
    Tensor Pu;             ///< constant-input solution at t = time_step (n)
    sets::Zonotope Cinput; ///< curvature enlargement of the constant input
};

/// What canonical_form returns: the system with B = I, the sets of its input and of its noise and
/// their constant parts.
struct CanonicalForm;

/// The homogeneous solution of one step: e^{A dt} X at the end of the
/// step, the enclosure of the whole step, and the curvature enlargement F X it contains.
struct HomogeneousSolution {
    /// The solution at the end of the step.
    sets::Zonotope time_point;
    /// The solution over the step.
    sets::Zonotope time_interval;
    /// The curvature error of the state.
    sets::Zonotope state_curvature;
};

/// The solution of one step for the constant input u: the set at the
/// end of the step, the curvature enlargement G u, and the enclosure conv(0, Ptp) + G u.
struct ConstantSolution {
    /// The solution at the end of the step.
    sets::Zonotope time_point;
    /// The curvature error of the input.
    sets::Zonotope input_curvature;
    /// The solution over the step.
    sets::Zonotope time_interval;
};

/// The solution of one step with a constant input: the
/// set at the end, the part of the input, the enclosure of the step and the two curvatures.
struct AffineSolution {
    /// The solution at the end of the step.
    sets::Zonotope time_point;
    /// The constant part of the input solution.
    sets::Zonotope constant;
    /// The solution over the step.
    sets::Zonotope time_interval;
    /// The curvature error of the state.
    sets::Zonotope state_curvature;
    /// The curvature error of the input.
    sets::Zonotope input_curvature;
};

/// One step of reach: the reachable sets
/// at the end and over the step, then the homogeneous solutions (time point, interval), the
/// time-varying and the constant part of the input, and the two curvatures.
struct OneStep {
    /// The solution at the end of the step.
    sets::Zonotope time_point;
    /// The solution over the step.
    sets::Zonotope time_interval;
    /// The homogeneous solution at the end of the step.
    sets::Zonotope homogeneous_time_point;
    /// The homogeneous solution over the step.
    sets::Zonotope homogeneous_time_interval;
    /// The time-varying part of the input solution.
    sets::Zonotope time_varying;
    /// The constant part of the input solution.
    sets::Zonotope constant;
    /// The curvature error of the state.
    sets::Zonotope state_curvature;
    /// The curvature error of the input.
    sets::Zonotope input_curvature;
};

/// What trajectory_error returns: the set of the errors of the constant flow, and the bounds of the
/// error c' x0 - d along the normal of a halfspace, from every start x0.
struct TrajectoryError {
    /// The set of the errors for the starts in R0.
    sets::Zonotope error;
    /// The box of the coefficient c.
    sets::Interval c_tilde;
    /// The interval of the offset d.
    sets::Interval d_tilde;
};

/// What a step carries to the next: the
/// homogeneous sets over the step and at its end, the first input solution (aux), the sum of the
/// input solutions so far (par; a box if wrapping-free) and the constant input (trans).
struct ReachState {
    /// The homogeneous solution of the step.
    sets::Zonotope homogeneous;
    /// The homogeneous solution at the end of the step.
    sets::Zonotope homogeneous_time_point;
    /// The auxiliary set of the input solution.
    sets::Zonotope aux;
    /// The set of the parameter-dependent part of the input.
    sets::Zonotope par;
    /// The set of the translation of the input.
    sets::Zonotope trans;
};

/// The sets of one step of init_reach or post with the state for the next.
struct ReachStep {
    /// The reachable set over the step.
    sets::Zonotope time_interval;
    /// The reachable set at the end of the step.
    sets::Zonotope time_point;
    /// The state that the next step starts from.
    ReachState state;
};

class NonlinearSys;
class LinearSysDT;


// The System --------------------------------------------------------------------------------------

/// The linear system x' = A x + B u + c + E w, y = C x + D u + k + F v.
class LinearSys : public ContDynamics {
  private:
    /// The dense A of a sparse system, formed once and shared by the copies of the system.
    struct DenseA {
        std::once_flag once;
        Tensor A;
    };


    // Data ----------------------------------------------------------------------------------------

    Tensor A_; ///< the state matrix (n, n); undefined for a sparse system
    std::shared_ptr<const SparseMatrix> A_sparse_; ///< the sparse A; null for a dense system
    std::shared_ptr<DenseA> dense_A_;              ///< the dense A of a sparse system, once formed
    std::optional<Tensor> B_; ///< the input matrix (n, m); none for an autonomous system
    std::optional<Tensor> c_; ///< the constant offset of the state (n); none: zero
    std::optional<Tensor> C_; ///< the output matrix (p, n); none: the identity
    std::optional<Tensor> D_; ///< the feedthrough matrix (p, m); none: zero
    std::optional<Tensor> k_; ///< the constant offset of the output (p); none: zero
    std::optional<Tensor> E_; ///< the disturbance matrix (n, r); none: no disturbance
    std::optional<Tensor> F_; ///< the noise matrix (p, s); none: no noise

  public:
    // Construction --------------------------------------------------------------------------------

    /// The autonomous system x' = A x, A (..., n, n).
    explicit LinearSys(Tensor A);

    /// x' = A x + B u with the output y = C x (C empty: y = x); A is a single matrix here.
    LinearSys(Tensor A, Tensor B, std::optional<Tensor> C = std::nullopt);

    /// The same with a sparse A (n, n): reach with alg::Krylov uses only its products with
    /// vectors; any other operation forms the dense A (like B) once, when it first needs it.
    LinearSys(SparseMatrix A, Tensor B, std::optional<Tensor> C = std::nullopt);

    /// The full system x' = A x + B u + c + E w, y = C x + D u + k + F v; none: as stated above.
    LinearSys(Tensor A, std::optional<Tensor> B, std::optional<Tensor> c, std::optional<Tensor> C,
              std::optional<Tensor> D = std::nullopt, std::optional<Tensor> k = std::nullopt,
              std::optional<Tensor> E = std::nullopt, std::optional<Tensor> F = std::nullopt);

    /// The full system with a sparse A (n, n), which needs B (zeros (n, 1) without an input).
    LinearSys(SparseMatrix A, Tensor B, std::optional<Tensor> c, std::optional<Tensor> C,
              std::optional<Tensor> D = std::nullopt, std::optional<Tensor> k = std::nullopt,
              std::optional<Tensor> E = std::nullopt, std::optional<Tensor> F = std::nullopt);


    // Basic ---------------------------------------------------------------------------------------

    /// The dense A (formed on first use for a sparse system).
    const Tensor &A() const;
    /// The sparse A of a system built from one, else null.
    const SparseMatrix *A_sparse() const noexcept { return A_sparse_.get(); }

    /// The input matrix B (n, m), if there is one.
    const std::optional<Tensor> &B() const noexcept { return B_; }

    /// The constant offset c (n) of the state, if there is one.
    const std::optional<Tensor> &c() const noexcept { return c_; }

    /// The output matrix C (p, n), if there is one.
    const std::optional<Tensor> &C() const noexcept { return C_; }

    /// The feedthrough matrix D (p, m), if there is one.
    const std::optional<Tensor> &D() const noexcept { return D_; }

    /// The constant offset k (p) of the output, if there is one.
    const std::optional<Tensor> &k() const noexcept { return k_; }

    /// The disturbance matrix E (n, r), if there is one.
    const std::optional<Tensor> &E() const noexcept { return E_; }

    /// The noise matrix F (p, s), if there is one.
    const std::optional<Tensor> &F() const noexcept { return F_; }

    /// The number r of disturbances (0 without E).
    int64_t disturbance_dim() const;

    /// The number s of noise inputs (0 without F).
    int64_t noise_dim() const;


    // Operators -----------------------------------------------------------------------------------

    /// Whether two linear systems are equal.
    bool operator==(const LinearSys &other) const { return isequal(other); }

    /// Whether two linear systems differ.
    bool operator!=(const LinearSys &other) const { return !isequal(other); }


    // Operations ----------------------------------------------------------------------------------

    /// A random system with B (n, m), C (p, n) and the eigenvalues of A in a box of the complex
    /// plane: n in 4..10, m in 1..3, p in 1..2 by default, the real parts
    /// in real_interval and the imaginary parts up to the smaller bound of imaginary_interval.
    static LinearSys
    generate_random(Rng &rng, std::optional<int64_t> state_dimension = std::nullopt,
                    std::optional<int64_t> input_dimension = std::nullopt,
                    std::optional<int64_t> output_dimension = std::nullopt,
                    const std::optional<sets::Interval> &real_interval = std::nullopt,
                    const std::optional<sets::Interval> &imaginary_interval = std::nullopt);

    /// Whether B = I and C = I (square, equal entries; without B, never; without C, as C = I),
    /// the form canonical_form produces.
    bool is_canonical_form() const;

    /// Equal if the matrices agree entrywise (A, B, C), up to tol (default: the repository
    /// tolerance); operator== and != use the default.
    bool isequal(const LinearSys &other, Tol tol = std::nullopt) const;

    /// The system sampled with the step time_step, inputs and disturbances held over a step:
    /// e^{A dt} and the integral of e^{A s} [B c E] over the step, from one exponential.
    LinearSysDT linear_sys_dt(double time_step) const;

    /// The system as a NonlinearSys, x' = A x + B u + c; NonlinearSys has no output map and no
    /// disturbance, so a system whose output is not the state, or with E or F, is refused with
    /// Error::not_supported. Not a batch of systems.
    NonlinearSys nonlinear_sys() const;

    /// Checks a problem against the system, as reach does: the initial set, the input set and
    /// t_final. Algorithms registered from Python get the same checks.
    void validate(const ReachProblem<> &problem) const;

    /// The same checks of a problem whose initial set is a polynomial zonotope (a template, so
    /// that a braced problem still means ReachProblem<>).
    template <std::same_as<ReachProblem<sets::PolyZonotope>> P>
    void validate(const P &problem) const;


    // Simulation ----------------------------------------------------------------------------------

    /// Trajectories from the points initial_state (..., N, n) at the times k*time_step (without it,
    /// every max_step): exact, with constant inputs (needs B) as rows (N, m) or one vector (m).
    /// One trajectory per start point (leading dimensions flattened, row-major).
    Trajectory simulate(const SimulationProblem &problem, const alg::LinearSimulate &alg) const;

    /// The simulate of every system (the default algorithm), beside those with an algorithm.
    // NOLINTBEGIN(clones): the one line that every system with its own simulate has
    using Dynamics::simulate;
    // NOLINTEND(clones)

    /// The same with the algorithm named `name` (cora::choices("LinearSys.simulate", "alg")) and
    /// its options by name.
    Trajectory simulate(const SimulationProblem &problem, std::string_view name,
                        const Options &options = {}) const;

    /// The same for an algorithm of one's own, whose run(sys, problem) computes the trajectories;
    /// the problem and the options are checked as for a built-in algorithm.
    Trajectory
    simulate(const SimulationProblem &problem,
             const alg::AlgorithmOf<Trajectory, LinearSys, SimulationProblem> &alg) const;

    /// simulate from `num_samples` random points of initial_set (any set) and inputs of input_set,
    /// drawn as alg samples them (alg::Exact: uniform, constant inputs); the problem is that of
    /// reach. rng is a fresh Rng(kSeed) if left out; a time_step of 0 gives every step.
    Trajectory simulate_random(const ReachProblem<sets::Set> &problem,
                               const alg::LinearSimulateRandom &alg, int64_t num_samples,
                               Rng &rng) const;

    /// The same from a fresh Rng(kSeed): the trajectories are the same at each call.
    Trajectory simulate_random(const ReachProblem<sets::Set> &problem,
                               const alg::LinearSimulateRandom &alg, int64_t num_samples) const;

    /// The default algorithm, dense output, with the generator rng.
    Trajectory simulate_random(const ReachProblem<sets::Set> &problem, int64_t num_samples,
                               Rng &rng) const;

    /// The default algorithm and a fresh Rng(kSeed).
    Trajectory simulate_random(const ReachProblem<sets::Set> &problem, int64_t num_samples) const;

    /// The same with the algorithm named `name` (cora::choices("LinearSys.simulate_random", "alg"))
    /// and its options by name.
    Trajectory simulate_random(const ReachProblem<sets::Set> &problem, std::string_view name,
                               int64_t num_samples, Rng &rng, const Options &options = {}) const;


    /// The same for an algorithm of one's own: its run(sys, problem) simulates from the points.
    Trajectory
    simulate_random(const ReachProblem<sets::Set> &problem,
                    const alg::AlgorithmOf<Trajectory, LinearSys, SimulationProblem> &alg,
                    int64_t num_samples, Rng &rng) const;

    /// The same from a fresh Rng(kSeed).
    Trajectory
    simulate_random(const ReachProblem<sets::Set> &problem,
                    const alg::AlgorithmOf<Trajectory, LinearSys, SimulationProblem> &alg,
                    int64_t num_samples) const;


    // Reachability --------------------------------------------------------------------------------

    /// The homogeneous solution plus the constant input u (n) and the offset c; without E.
    AffineSolution affine_solution(const sets::Zonotope &X, const Tensor &u, double time_step,
                                   int taylor_terms) const;

    /// The system x' = A x + u, y = C x + v with u in B U + c + E W and v in D U + k + F V, each
    /// set centered and its center apart; u_vec (m, K) is a constant input per step, v_vec (s, K +
    /// 1) a constant noise per time point (default 0).
    CanonicalForm canonical_form(const sets::Zonotope &U,
                                 const std::optional<Tensor> &u_vec = std::nullopt,
                                 const std::optional<sets::Zonotope> &W = std::nullopt,
                                 const std::optional<sets::Zonotope> &V = std::nullopt,
                                 const std::optional<Tensor> &v_vec = std::nullopt) const;

    /// The interval matrix G(A, time_step, taylor_terms) that encloses the curvature of the input
    /// solution: multiplied with u, it bounds what the input does between two time points.
    sets::Interval correction_matrix_input(double time_step, int taylor_terms) const;

    /// The interval matrix F(A, time_step, taylor_terms) that encloses the curvature of the
    /// trajectories between two time points when multiplied with the set at the first.
    sets::Interval correction_matrix_state(double time_step, int taylor_terms) const;

    /// The error that the input solution picks up over a step, enclosed adaptively: the Taylor
    /// series of Vdyn is cut where the gain falls below
    /// zeta_tabs, or at taylor_terms >= 2 if given.
    sets::Zonotope error_solution_adaptive(const sets::Zonotope &Vdyn,
                                           const std::optional<sets::Zonotope> &Vstat,
                                           double time_step, double zeta_tabs,
                                           std::optional<int> taylor_terms = std::nullopt) const;

    /// The error box [-W, W] of the series sum_{i<=taylor_terms} |A|^i dt^i / i! against
    /// e^{|A| dt}; multiplied with dt it bounds the truncated series of the input.
    sets::Interval expm_remainder(double time_step, int taylor_terms) const;

    /// e^{A dt} X, the enclosure of the step and F X.
    HomogeneousSolution homogeneous_solution(const sets::Zonotope &X, double time_step,
                                             int taylor_terms) const;

    /// The first step of the algorithm "standard" or "wrapping_free" from Rinit with the input
    /// set U and the constant input u_trans (m); the center of U and the offset c join it; post
    /// continues from it. Without E.
    ReachStep init_reach(const sets::Zonotope &R_init, const std::optional<sets::Zonotope> &U,
                         const std::optional<Tensor> &u_trans, const alg::LinearReach &alg) const;

    /// What the input u(t) in U (needs B) and the offset c add over one step of reach; without E.
    InputSolution input_solution(const sets::Zonotope &U, double time_step, int taylor_terms) const;

    /// One step of reach from X with the input set U and the constant input u (n) of the state
    /// space; the offset c and the center of U join u. Not a batch of systems, and without E.
    OneStep one_step(const sets::Zonotope &X, const sets::Zonotope &U, const Tensor &u,
                     double time_step, int taylor_terms) const;

    /// The output sets y = C x + k of every set of R (R itself without C and k); a system with D or
    /// F needs the problem.
    ReachSet<> output_set(const ReachSet<> &R) const;

    /// The output sets C X + D U + k + F V of every set X of R, with the input set U and the noise
    /// set V of the problem.
    ReachSet<> output_set(const ReachSet<> &R, const ReachProblem<> &problem) const;

    /// The solution of one step for a constant input in U:
    /// A^-1 (e^{A dt} - I) U where that is accurate, else the truncated series. Not a batch.
    ConstantSolution particular_solution_constant(const sets::Zonotope &U, double time_step,
                                                  int taylor_terms) const;

    /// The solution at the end of the step of the input u(t) in U, whose terms A^i are kept
    /// apart; U is a set of the state space.
    sets::Zonotope particular_solution_time_varying(const sets::Zonotope &U, double time_step,
                                                    int taylor_terms) const;

    /// The step after state: the algorithm of alg, whose time_step and
    /// taylor_terms are those of init_reach.
    ReachStep post(const ReachState &state, const alg::LinearReach &alg) const;

    /// The reachable sets from problem.initial_set to t_final, for every u(t) in input_set and w(t)
    /// in disturbance_set, by the algorithm (alg::Standard, alg::Krylov, one of one's own, which
    /// gets c and E w as inputs); Krylov's and Inner's sets are those of the output, with noise.
    ReachSet<> reach(const ReachProblem<> &problem, const alg::ReachOf<LinearSys> &alg) const;

    /// The same with the algorithm named `name` (cora::choices("LinearSys.reach", "alg")) and its
    /// options by name.
    ReachSet<> reach(const ReachProblem<> &problem, std::string_view name,
                     const Options &options = {}) const;

    /// Refuses an algorithm that does not fit this system, at compile time.
    template <alg::DoesNotFit<alg::ReachOf<LinearSys>> AlgorithmThatDoesNotFitThisSystem>
    ReachSet<> reach(const ReachProblem<> &,
                     const AlgorithmThatDoesNotFitThisSystem &) const = delete;

    /// The reachable sets from a polynomial zonotope, which stays one through every step, by the
    /// algorithm (alg::Standard, alg::WrappingFree or one of one's own).
    /// (Templates, so that a braced problem still means ReachProblem<>.)
    template <std::same_as<ReachProblem<sets::PolyZonotope>> P>
    ReachSet<sets::PolyZonotope>
    reach(const P &problem, const alg::ReachOf<LinearSys, sets::PolyZonotope> &alg) const;

    /// The same with the algorithm named `name` (cora::choices("LinearSys.reach", "alg")) and its
    /// options by name.
    template <std::same_as<ReachProblem<sets::PolyZonotope>> P>
    ReachSet<sets::PolyZonotope> reach(const P &problem, std::string_view name,
                                       const Options &options = {}) const;

    /// Refuses an algorithm that does not fit this system, at compile time.
    template <alg::DoesNotFit<alg::ReachOf<LinearSys, sets::PolyZonotope>>
                  AlgorithmThatDoesNotFitThisSystem>
    ReachSet<sets::PolyZonotope> reach(const ReachProblem<sets::PolyZonotope> &,
                                       const AlgorithmThatDoesNotFitThisSystem &) const = delete;

    /// As reach, but each step's time-interval set is passed to on_time_interval and nothing is
    /// stored (HEAT04's 1387 outputs over 8000 steps would take 250 GB); the returned ReachSet has
    /// no sets. The algorithm must go step by step (Error::not_supported otherwise).
    ReachSet<> reach(const ReachProblem<> &problem, const alg::ReachOf<LinearSys> &alg,
                     const std::function<void(const sets::Zonotope &)> &on_time_interval) const;

    /// The states from which the target of the problem is reached at t_final, by the algorithm
    /// (alg::BackwardAe or alg::BackwardEa, or one of one's own); the set at -t_final is
    /// time_point[0], the sets per step time_interval (time "interval").
    ReachSet<sets::Set> reach_backward(const BackwardProblem &problem,
                                       const alg::BackwardOf &alg) const;

    /// The same with the algorithm named `name` (cora::choices("LinearSys.reach_backward", "alg"))
    /// and its options by name.
    ReachSet<sets::Set> reach_backward(const BackwardProblem &problem, std::string_view name,
                                       const Options &options = {}) const;

    /// Refuses an algorithm that does not fit this operation, at compile time.
    template <alg::DoesNotFit<alg::BackwardOf> AlgorithmThatDoesNotFitThisOperation>
    ReachSet<sets::Set> reach_backward(const BackwardProblem &,
                                       const AlgorithmThatDoesNotFitThisOperation &) const = delete;

    /// The error of the trajectories of x' = A x + u from R0 to the constant flow exact at t_c,
    /// for t in [t_min, t_max], t_min >= 0; f holds the flows (dim) that both follow in addition
    /// (one entry: the same); the series stops at `order` >= 1; u and n are vectors (dim).
    TrajectoryError trajectory_error(const std::vector<Tensor> &f, const Tensor &u,
                                     const sets::Zonotope &R0, double t_min, double t_max,
                                     double t_c, int order, const Tensor &n) const;

    /// Checks the arguments that every step operation shares: X in the state space, time_step > 0,
    /// taylor_terms >= 1; op names the operation in the message.
    void validate_step(const sets::Zonotope &X, double time_step, int taylor_terms) const;


    // Verification --------------------------------------------------------------------------------

    /// Whether every specification holds up to t_final for the outputs, for every input,
    /// disturbance and noise in the sets of the problem. `specs` are over the output space.
    VerifyResult verify(const ReachProblem<> &problem,
                        const std::vector<specification::Specification> &specs,
                        const alg::LinearVerify &alg = {}) const;

    /// The same with the algorithm named `name` (cora::choices("LinearSys.verify", "alg")) and its
    /// options by name.
    VerifyResult verify(const ReachProblem<> &problem,
                        const std::vector<specification::Specification> &specs,
                        std::string_view name, const Options &options = {}) const;

    /// The same for an algorithm of one's own, whose run(sys, problem, specs) decides; the problem
    /// and the options are checked as for a built-in algorithm.
    VerifyResult
    verify(const ReachProblem<> &problem, const std::vector<specification::Specification> &specs,
           const alg::Algorithm<VerifyResult(const LinearSys &, const ReachProblem<> &,
                                             const std::vector<specification::Specification> &)>
               &alg) const;


    // Conformance and identification --------------------------------------------------------------

    /// The system x' = A x + B u + c fit to trajectories, resampled at their mean time step.
    static LinearSys identify(const Trajectory &trajectories, const alg::LinearIdentify &alg);

    /// The same with the algorithm named `name` (cora::choices("LinearSys.identify", "alg")) and
    /// its options by name.
    static LinearSys identify(const Trajectory &trajectories, std::string_view name,
                              const Options &options = {});

    /// The same for an algorithm of one's own, whose run(trajectories) fits the system.
    static LinearSys identify(const Trajectory &trajectories,
                              const alg::Algorithm<LinearSys(const Trajectory &)> &alg);

  protected:
    // Implementation of ContDynamics --------------------------------------------------------------

    int64_t dim_impl() const override { return A_sparse_ ? A_sparse_->rows() : A_.shape().back(); }
    /// The number m of inputs (0 without B and D).
    int64_t input_dim_impl() const override;
    int64_t output_dim_impl() const override { return C_ ? C_->shape()[0] : dim(); }
    Record record_impl() const override;
    Trajectory simulate_impl(const SimulationProblem &problem) const override;
    Tensor dynamics_impl(const Tensor &x, const std::optional<Tensor> &u) const override;
    Tensor flow_impl(const Tensor &x, const std::optional<Tensor> &u, double tau) const override;

  private:
    // Private -------------------------------------------------------------------------------------

    /// The points of simulate per time point, each (..., N, n).
    std::vector<Tensor> simulate_points(const SimulationProblem &problem,
                                        const alg::LinearSimulate &alg) const;
};

/// The reach of a polynomial zonotope by an algorithm (see reach above).
template <>
ReachSet<sets::PolyZonotope>
LinearSys::reach(const ReachProblem<sets::PolyZonotope> &problem,
                 const alg::ReachOf<LinearSys, sets::PolyZonotope> &alg) const;
/// The reach of a polynomial zonotope by the name of an algorithm (see reach above).
template <>
ReachSet<sets::PolyZonotope> LinearSys::reach(const ReachProblem<sets::PolyZonotope> &problem,
                                              std::string_view name, const Options &options) const;

/// The checks of a problem of a polynomial zonotope (see validate above).
template <>
void LinearSys::validate(const ReachProblem<sets::PolyZonotope> &problem) const;

/// canonical_form's result; defined after LinearSys, which it holds.
struct CanonicalForm {
    /// The system x' = A x + u, y = C x + v.
    LinearSys sys;
    /// The set of the input u around 0.
    sets::Zonotope U;
    /// The constant part of the input (n, K).
    Tensor u;
    /// The set of the noise v; none for a system without D, k and F.
    std::optional<sets::Zonotope> V = std::nullopt;
    /// The constant part of the noise (p, K), for K > 1 steps (p, K + 1); none as V.
    std::optional<Tensor> v = std::nullopt;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
