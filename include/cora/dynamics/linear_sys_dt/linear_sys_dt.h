// linear_sys_dt - the class of discrete-time linear systems
//
//           x(k+1) = A x(k) + B u(k) + c + E w(k),   y(k) = C x(k) + D u(k) + k + F v(k)
//
// Every matrix but A is optional: without B and D the system has no input, c and k are zero, C is
// the identity, and without E and F there is no disturbance and no noise. The uncertain quantities
// of reach and of conformance are sets of deviations from a nominal run: x(0) in x0 + R0, u(k) in
// u_nom(k) + U, w(k) in W, v(k) in V. All arrays are Tensors, so a system, its simulation, its
// reachable sets and its conformance cost run on any backend and device, and on torch gradients
// flow from the measurements and the matrices to the result. Raises
// Error::wrong_input_in_constructor if A is not square, B or E have not the n rows of A, C has not
// its n columns, D has not the rows of C (of A without C) and the columns of B, c has not the
// length of A, k not that of the output, F not the rows of C, or time_step is not positive and
// finite.
//
// Syntax:
//           LinearSysDT sys(A, time_step);
//           LinearSysDT sys(A, B, c, C, D, k, E, F, time_step);
//
// Inputs:
//           A - state matrix (n, n)
//           B - input matrix (n, m); default: none, no inputs
//           c - offset of the state (n), or a column (n, 1); default: zero
//           C - output matrix (p, n); default: none, the identity
//           D - feedthrough matrix (p, m); default: none, zero
//           k - offset of the output (p), or a column (p, 1); default: zero
//           E - disturbance matrix (n, r); default: none, no disturbance
//           F - noise matrix (p, s); default: none, no noise
//           time_step - the sampling time, positive and finite
//
// Outputs:
//           sys - the system; an absent matrix stays absent and the operations read it as stated
//             above
//
// See also: cora/dynamics/trajectory/trajectory.h, cora/dynamics/linear_sys/linear_sys.h

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   17-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSysDT/linearSysDT.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/algorithms/conform.h"
#include "cora/dynamics/dynamics/algorithms/conform_white.h"
#include "cora/dynamics/dynamics/algorithms/linear_identify.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_isconform.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_observe.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/options_by_name.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <concepts>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cora::dynamics {
// Declarations ------------------------------------------------------------------------------------

class LinearARX;
class LinearSys;


// The System --------------------------------------------------------------------------------------

/// The discrete-time linear system x(k+1) = A x + B u + c + E w.
class LinearSysDT : public DiscDynamics {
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

  public:
    // Construction --------------------------------------------------------------------------------

    /// The autonomous system x(k+1) = A x(k), y = x, with the sampling time time_step.
    LinearSysDT(Tensor A, double time_step);

    /// The full system; an absent matrix is described above.
    LinearSysDT(Tensor A, std::optional<Tensor> B, std::optional<Tensor> c, std::optional<Tensor> C,
                std::optional<Tensor> D, std::optional<Tensor> k, std::optional<Tensor> E,
                std::optional<Tensor> F, double time_step);


    // Basic ---------------------------------------------------------------------------------------

    /// The state matrix A (n, n).
    const Tensor &A() const noexcept { return A_; }

    /// The input matrix B (n, m), if there is one.
    const std::optional<Tensor> &B() const noexcept { return B_; }

    /// The output matrix C (p, n), if there is one.
    const std::optional<Tensor> &C() const noexcept { return C_; }

    /// The feedthrough matrix D (p, m), if there is one.
    const std::optional<Tensor> &D() const noexcept { return D_; }

    /// The constant offset c (n), if there is one.
    const std::optional<Tensor> &c() const noexcept { return c_; }

    /// The output offset k (p), if there is one.
    const std::optional<Tensor> &k() const noexcept { return k_; }

    /// The disturbance matrix E (n, r), if there is one.
    const std::optional<Tensor> &E() const noexcept { return E_; }

    /// The number r of disturbances (0 without E).
    int64_t disturbance_dim() const;

    /// The noise matrix F (p, s), if there is one.
    const std::optional<Tensor> &F() const noexcept { return F_; }

    /// The number s of noise inputs (0 without F).
    int64_t noise_dim() const;


    // Operations ----------------------------------------------------------------------------------

    /// The equivalent linear ARX model of the input [u; w; v]: "observer" of the
    /// least order (the observability index) or "cayley_hamilton" of order n; E, F the identity
    /// where the system has none; the offsets c and k must be absent.
    LinearARX linear_arx(const std::string &method = "observer") const;

    /// The continuous-time system whose sampling with the time step of this one, the input held,
    /// is this system: A, B from the matrix logarithm of [A B; 0 I] / dt, and the same C.
    LinearSys linear_sys() const;

    /// The estimates of the state at the K steps of the measurements: sets that enclose x(k) for
    /// every disturbance in W and noise in V that explains the measurements (see linear_observe.h).
    ReachSet<sets::Set> observe(const ObserveProblem &problem,
                                const alg::LinearObserve &alg = alg::FRadA{}) const;

    /// The same with the observer named `name` (cora::choices("LinearSysDT.observe", "alg")) and
    /// its options by name.
    ReachSet<sets::Set> observe(const ObserveProblem &problem, std::string_view name,
                                const Options &options = {}) const;

    /// The same for an observer of one's own, whose run(sys, problem) gives the estimates.
    ReachSet<sets::Set>
    observe(const ObserveProblem &problem,
            const alg::Algorithm<ReachSet<sets::Set>(const LinearSysDT &, const ObserveProblem &)>
                &alg) const;


    // Simulation ----------------------------------------------------------------------------------

    using Dynamics::simulate;

    /// Runs from the rows of x0 (M, n) over t_final / time_step steps under the inputs u, the
    /// disturbances w and the noise v: each one vector, (steps, .) or (steps + 1, .) per step, or
    /// with a leading M per run. The runs as a Trajectory with x and y.
    Trajectory simulate(const Tensor &x0, double t_final,
                        const std::optional<Tensor> &u = std::nullopt,
                        const std::optional<Tensor> &w = std::nullopt,
                        const std::optional<Tensor> &v = std::nullopt) const;

    /// A run from x0 whose input, chosen in U at each step, moves the state into targets[k] at
    /// step k+1 for the disturbance drawn from W; outputs with noise from V.
    Trajectory simulate_constrained(const Tensor &x0, const std::vector<sets::Zonotope> &targets,
                                    const sets::Zonotope &U, const std::optional<sets::Zonotope> &W,
                                    const std::optional<sets::Zonotope> &V, Rng &rng) const;

    /// simulate_random "constrained": num_samples runs of simulate_constrained into `targets`, from
    /// ceil(num_samples frac_vert) extreme and otherwise inner points of problem.initial_set, with
    /// problem.input_set, disturbance_set and noise_set.
    Trajectory simulate_random(const ReachProblem<> &problem,
                               const std::vector<sets::Zonotope> &targets, int64_t num_samples,
                               Rng &rng, double frac_vert = 0.5) const;


    // Reachability --------------------------------------------------------------------------------

    /// The outputs of the reachable states R: time_point[k] = output_set(R.time_point[k], problem,
    /// k).
    ReachSet<> output_set(const ReachSet<> &R, const ReachProblem<> &problem) const;

    /// The outputs C R + D (U + u) + k + F V of the states R at step `step`.
    sets::Zonotope output_set(const sets::Zonotope &R, const ReachProblem<> &problem,
                              int64_t step = 0) const;

    /// The reachable states at the multiples of the sampling time: time_point, from
    /// problem.initial_set under u_nom + U and W, by the algorithm (alg::DiscreteStandard or one
    /// of one's own); the outputs, under V, are output_set(R, problem).
    ReachSet<> reach(const ReachProblem<> &problem, const alg::ReachOf<LinearSysDT> &alg) const;

    /// The same with the algorithm named `name` (cora::choices("LinearSysDT.reach", "alg")) and its
    /// options by name.
    ReachSet<> reach(const ReachProblem<> &problem, std::string_view name,
                     const Options &options = {}) const;

    /// Refuses an algorithm that does not fit this system, at compile time.
    template <alg::DoesNotFit<alg::ReachOf<LinearSysDT>> AlgorithmThatDoesNotFitThisSystem>
    ReachSet<> reach(const ReachProblem<> &,
                     const AlgorithmThatDoesNotFitThisSystem &) const = delete;

    /// The reachable states from a polynomial zonotope, which stays one through every step, by the
    /// algorithm (alg::DiscreteStandard or one of one's own).
    /// (Templates, so that a braced problem still means ReachProblem<>.)
    template <std::same_as<ReachProblem<sets::PolyZonotope>> P>
    ReachSet<sets::PolyZonotope>
    reach(const P &problem, const alg::ReachOf<LinearSysDT, sets::PolyZonotope> &alg) const;

    /// The same with the algorithm named `name` (cora::choices("LinearSysDT.reach", "alg")) and its
    /// options by name.
    template <std::same_as<ReachProblem<sets::PolyZonotope>> P>
    ReachSet<sets::PolyZonotope> reach(const P &problem, std::string_view name,
                                       const Options &options = {}) const;

    /// Refuses an algorithm that does not fit this system, at compile time.
    template <alg::DoesNotFit<alg::ReachOf<LinearSysDT, sets::PolyZonotope>>
                  AlgorithmThatDoesNotFitThisSystem>
    ReachSet<sets::PolyZonotope> reach(const ReachProblem<sets::PolyZonotope> &,
                                       const AlgorithmThatDoesNotFitThisSystem &) const = delete;


    // Conformance and identification --------------------------------------------------------------

    /// Reachset conformance synthesis (white box): the sets of problem scaled and
    /// moved so that the reachable outputs hold every measurement of the test suite at least cost.
    ConformResult conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                          const alg::Conform &alg = alg::ConformWhite{}) const;

    /// The same with the algorithm named `name` (cora::choices("LinearSysDT.conform", "alg")) and
    /// its options by name.
    ConformResult conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                          std::string_view name, const Options &options = {}) const;

    /// The same for an algorithm of one's own, whose run(sys, test_suite, problem) decides.
    ConformResult
    conform(const Trajectory &test_suite, const ReachProblem<> &problem,
            const alg::Algorithm<ConformResult(const LinearSysDT &, const Trajectory &,
                                               const ReachProblem<> &)> &alg) const;

    /// The general output matrices of `steps` time points and, given the nominal initial states x0
    /// (M, n) and inputs u (M, K_u, m), the nominal run.
    GeneralOutputModel general_output_model(int64_t steps,
                                            const std::optional<Tensor> &x0 = std::nullopt,
                                            const std::optional<Tensor> &u = std::nullopt) const;

    /// The system [A c B] fit to the trajectories: the states of every
    /// trajectory, resampled at time_step (default: their mean step).
    static LinearSysDT identify(const Trajectory &trajectories, const alg::LinearIdentify &alg,
                                std::optional<double> time_step = std::nullopt);

    /// The same with the algorithm named `name` (cora::choices("LinearSysDT.identify", "alg")) and
    /// its options by name.
    static LinearSysDT identify(const Trajectory &trajectories, std::string_view name,
                                std::optional<double> time_step = std::nullopt,
                                const Options &options = {});

    /// The same for an algorithm of one's own, whose run(trajectories, time_step) fits the system.
    static LinearSysDT
    identify(const Trajectory &trajectories,
             const alg::Algorithm<LinearSysDT(const Trajectory &, std::optional<double>)> &alg,
             std::optional<double> time_step = std::nullopt);

    /// Reachset conformance checking: whether every measurement lies in
    /// its reachable output set, up to tol (default: the repository tolerance); t_final infinity
    /// checks every horizon by Corollary 1 of [Liu et al.], which needs the measured states.
    ConformCheck isconform(const Trajectory &test_suite, const ReachProblem<> &problem,
                           Tol tol = std::nullopt) const;

    /// The same by the algorithm alg: alg::IsconformDyn (the check above) or
    /// alg::IsconformBruteForce (the reachable output sets of every test case).
    ConformCheck isconform(const Trajectory &test_suite, const ReachProblem<> &problem,
                           const alg::LinearIsconform &alg, Tol tol = std::nullopt) const;

    /// The same with the algorithm named `name` (cora::choices("LinearSysDT.isconform", "alg"))
    /// and its options by name.
    ConformCheck isconform(const Trajectory &test_suite, const ReachProblem<> &problem,
                           std::string_view name, const Options &options = {},
                           Tol tol = std::nullopt) const;

  protected:
    // Implementation of DiscDynamics --------------------------------------------------------------

    int64_t dim_impl() const override { return A_.shape().back(); }
    /// The number m of inputs (0 without B and D).
    int64_t input_dim_impl() const override;
    int64_t output_dim_impl() const override;
    Record record_impl() const override;
    Trajectory simulate_impl(const SimulationProblem &problem) const override;
};

/// The reach of a polynomial zonotope by an algorithm (see reach above).
template <>
ReachSet<sets::PolyZonotope>
LinearSysDT::reach(const ReachProblem<sets::PolyZonotope> &problem,
                   const alg::ReachOf<LinearSysDT, sets::PolyZonotope> &alg) const;
/// The reach of a polynomial zonotope by the name of an algorithm (see reach above).
template <>
ReachSet<sets::PolyZonotope> LinearSysDT::reach(const ReachProblem<sets::PolyZonotope> &problem,
                                                std::string_view name,
                                                const Options &options) const;

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
