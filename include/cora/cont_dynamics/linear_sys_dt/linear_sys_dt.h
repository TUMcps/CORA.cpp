// linear_sys_dt - the discrete-time linear system x(k+1) = A x + B u + c + E w, as linearSysDT
//
// The output is y(k) = C x + D u + k + F v. Every matrix but A is optional: B, D absent mean no
// input, c, k zero, C the identity, E, F no disturbance and no noise. The uncertain quantities of
// reach and of conformance are sets of deviations from a nominal run (CORA's convention): x(0) in
// x0 + R0, u(k) in u_nom(k) + U, w(k) in W, v(k) in V. All arrays are Tensors, so a system, its
// simulation, its reachable sets and its conformance cost run on any backend and device, and on
// torch gradients flow from the measurements and the matrices to the result.
//
// Syntax:
//           LinearSysDT sys(A, dt);
//           LinearSysDT sys(A, B, c, C, D, k, E, F, dt);
//           Trajectory T = sys.simulate(x0, t_final, u);
//           ConformResult r = sys.conform(suite, {.initial_set = R0, .input_set = U});
//
// Operations:
//           the constructors (linear_sys_dt.cpp), simulate, reach, output_set, compute_go,
//           identify, conform, isconform, linear_arx (one file each); the private algorithms of
//           conform and identify in private/
//
// See also: cora/cont_dynamics/trajectory/trajectory.h,
//           cora/cont_dynamics/linear_sys/linear_sys.h

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSysDT/linearSysDT.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/cont_set/zonotope/zonotope.h"

#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {
// Declarations ------------------------------------------------------------------------------------

class LinearARX;


// The System --------------------------------------------------------------------------------------

/// The discrete-time linear system x(k+1) = A x + B u + c + E w.
class LinearSysDT {
  private:
    // Data ----------------------------------------------------------------------------------------

    Tensor A_;                ///< the state matrix (n, n)
    std::optional<Tensor> B_; ///< the input matrix (n, m); none without inputs
    std::optional<Tensor> c_; ///< the constant offset of the state (n); none: zero
    std::optional<Tensor> C_; ///< the output matrix (p, n); none: the identity
    std::optional<Tensor> D_; ///< the feedthrough matrix (p, m); none: zero
    std::optional<Tensor> k_; ///< the constant offset of the output (p); none: zero
    std::optional<Tensor> E_; ///< the disturbance matrix (n, r); none: no disturbance
    std::optional<Tensor> F_; ///< the noise matrix (p, s); none: no noise
    double time_step_;        ///< the sampling time

  public:
    // Construction --------------------------------------------------------------------------------

    /// The autonomous system x(k+1) = A x(k), y = x, with the sampling time time_step.
    LinearSysDT(Tensor A, double time_step);

    /// The full system; an absent matrix is described above (CORA's argument order).
    LinearSysDT(Tensor A, std::optional<Tensor> B, std::optional<Tensor> c, std::optional<Tensor> C,
                std::optional<Tensor> D, std::optional<Tensor> k, std::optional<Tensor> E,
                std::optional<Tensor> F, double time_step);


    // Basic ---------------------------------------------------------------------------------------

    /// The state matrix A (n, n).
    const Tensor &A() const noexcept { return A_; }

    /// The input matrix B (n, m), if there is one.
    const std::optional<Tensor> &B() const noexcept { return B_; }

    /// The constant offset c (n), if there is one.
    const std::optional<Tensor> &c() const noexcept { return c_; }

    /// The output matrix C (p, n), if there is one.
    const std::optional<Tensor> &C() const noexcept { return C_; }

    /// The feedthrough matrix D (p, m), if there is one.
    const std::optional<Tensor> &D() const noexcept { return D_; }

    /// The output offset k (p), if there is one.
    const std::optional<Tensor> &k() const noexcept { return k_; }

    /// The disturbance matrix E (n, r), if there is one.
    const std::optional<Tensor> &E() const noexcept { return E_; }

    /// The noise matrix F (p, s), if there is one.
    const std::optional<Tensor> &F() const noexcept { return F_; }

    /// The sampling time of the system.
    double time_step() const noexcept { return time_step_; }

    /// The number n of states.
    int64_t dim() const { return A_.shape().back(); }

    /// The number m of inputs (0 without B and D).
    int64_t input_dim() const;

    /// The number p of outputs.
    int64_t output_dim() const;

    /// The number r of disturbances (0 without E).
    int64_t disturbance_dim() const;

    /// The number s of noise inputs (0 without F).
    int64_t noise_dim() const;


    // Operations ----------------------------------------------------------------------------------

    /// The equivalent linear ARX model of the input [u; w; v] (CORA's linearARX): "observer" of the
    /// least order (the observability index) or "cayley_hamilton" of order n; E, F the identity
    /// where the system has none; the offsets c and k must be absent.
    LinearARX linear_arx(const std::string &method = "observer") const;


    // Simulation ----------------------------------------------------------------------------------

    /// Runs from the rows of x0 (M, n) over t_final / time_step steps under the inputs u, the
    /// disturbances w and the noise v: each one vector, (steps, .) or (steps + 1, .) per step, or
    /// with a leading M per run (CORA's simulate). The runs as a Trajectory with x and y.
    Trajectory simulate(const Tensor &x0, double t_final,
                        const std::optional<Tensor> &u = std::nullopt,
                        const std::optional<Tensor> &w = std::nullopt,
                        const std::optional<Tensor> &v = std::nullopt) const;


    // Reachability --------------------------------------------------------------------------------

    /// The outputs of the reachable states R: time_point[k] = output_set(R.time_point[k], problem,
    /// k) (CORA's outputSet at every time point).
    ReachSet<> output_set(const ReachSet<> &R, const ReachProblem<> &problem) const;

    /// The outputs C R + D (U + u) + k + F V of the states R at step `step` (CORA's outputSet).
    sets::Zonotope output_set(const sets::Zonotope &R, const ReachProblem<> &problem,
                              int64_t step = 0) const;

    /// The reachable states at the multiples of the sampling time (CORA's reach, linAlg
    /// "standard"): time_point, from problem.initial_set under u_nom + U and W; the outputs,
    /// under V, are output_set(R, problem).
    ReachSet<> reach(const ReachProblem<> &problem, const alg::LinearDiscreteReach &alg) const;


    // Conformance and identification --------------------------------------------------------------

    /// The GO matrices of `steps` time points and, given the nominal initial states x0 (M, n) and
    /// inputs u (M, K_u, m), the nominal run (CORA's computeGO).
    GOModel compute_go(int64_t steps, const std::optional<Tensor> &x0 = std::nullopt,
                       const std::optional<Tensor> &u = std::nullopt) const;

    /// Reachset conformance synthesis (CORA's conform, white box): the sets of problem scaled and
    /// moved so that the reachable outputs hold every measurement of the test suite at least cost.
    ConformResult conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                          const alg::Conform &alg = alg::ConformWhite{}) const;

    /// The system [A c B] fit to the trajectories (CORA's identify): the states of every
    /// trajectory, resampled at time_step (default: their mean step).
    static LinearSysDT identify(const Trajectory &trajectories, const alg::LinearIdentify &alg,
                                std::optional<double> time_step = std::nullopt);

    /// Reachset conformance checking (CORA's isconform "dyn"): whether every measurement lies in
    /// its reachable output set, up to tol (default: the repository tolerance); t_final infinity
    /// checks every horizon by Corollary 1 of [Liu et al.], which needs the measured states.
    ConformCheck isconform(const Trajectory &test_suite, const ReachProblem<> &problem,
                           Tol tol = std::nullopt) const;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
