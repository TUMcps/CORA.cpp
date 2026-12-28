// nonlinear_sys_dt - the class of discrete-time nonlinear systems
//
//           x(k+1) = f(x(k), u(k)),   y(k) = g(x(k), u(k))
//
// The dynamics f and the output equation g (default y = x) are written on symbolic states and
// inputs (cora/global/expr.h) and held as two NonlinearSys, so the Jacobians, Hessians and third
// derivatives that reach needs are those of the continuous class. A single system and a single
// initial set: no batches. The sampling time dt is part of the system.
//
// Syntax:
//           NonlinearSysDT sys(f, n, dt);
//           NonlinearSysDT sys(f, n, m, dt);
//           NonlinearSysDT sys(f, n, m, dt, g, r);
//
// Inputs:
//           f - the dynamics, written on symbolic states x[0..n-1] and inputs u[0..m-1]: f(x), or
//             f(x, u) returning one expression per state
//           n - the number of states
//           m - the number of inputs
//           dt - the sampling time, positive and finite
//           g - the output equation g(x, u), returning one expression per output
//           r - the number of outputs
//
// Outputs:
//           sys - the discrete-time nonlinear system x(k+1) = f(x(k), u(k)) with n states and m
//             inputs, the output y = x without g, and y = g(x, u) with r outputs with it
//
// See also: cora/dynamics/nonlinear_sys/nonlinear_sys.h, cora/dynamics/algorithms.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       24-November-2026
// Last update:   14-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff, Niklas Kochdumper, Laura Luetzow
// CORA: contDynamics/@nonlinearSysDT/nonlinearSysDT.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/algorithms/conform.h"
#include "cora/dynamics/dynamics/algorithms/conform_white.h"
#include "cora/dynamics/dynamics/algorithms/dmd.h"
#include "cora/dynamics/dynamics/algorithms/nonlinear_identify.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_observe.h"
#include "cora/dynamics/linear_sys_dt/algorithms/observe_problem.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/options_by_name.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <concepts>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

namespace cora::dynamics {
// The System --------------------------------------------------------------------------------------

/// The discrete-time nonlinear system x(k+1) = f(x(k), u(k)).
class NonlinearSysDT : public DiscDynamics {
  private:
    // Data ----------------------------------------------------------------------------------------

    NonlinearSys state_;  ///< the dynamics f of the states, as a NonlinearSys
    NonlinearSys output_; ///< the output equation g, as a NonlinearSys

  public:
    // Construction --------------------------------------------------------------------------------

    /// The system x(k+1) = f(x(k)) of dimension n with sampling time dt; f is called once, here.
    NonlinearSysDT(const VectorField &f, int64_t n, double time_step);

    /// The system x(k+1) = f(x(k), u(k)) with n states and m inputs; the output is y = x.
    NonlinearSysDT(const InputVectorField &f, int64_t n, int64_t m, double time_step);

    /// The same with the output equation y = g(x, u) of r components.
    NonlinearSysDT(const InputVectorField &f, int64_t n, int64_t m, double time_step,
                   const InputVectorField &g, int64_t r);


    // Basic ---------------------------------------------------------------------------------------

    /// f as a NonlinearSys (its Jacobians and derivatives are those of the step map).
    const NonlinearSys &state_equation() const { return state_; }
    /// g as a NonlinearSys with r components.
    const NonlinearSys &output_equation() const { return output_; }
    /// Whether the output equation is linear (all its second derivatives vanish identically).
    bool output_is_linear() const { return output_.is_affine(); }

    /// f at x and the input u: rows (N, n) and (N, m) or (m), or vectors.
    Tensor next_state(const Tensor &x, const std::optional<Tensor> &u = std::nullopt) const;
    /// g at x and u.
    Tensor output(const Tensor &x, const std::optional<Tensor> &u = std::nullopt) const;


    // Operations ----------------------------------------------------------------------------------

    /// The estimates of the state at the K steps of the measurements by the observer (FRadA,
    /// FRadB, FRadC, VolMinA or VolMinB; y = g(x, u) linear), linearized with `lin`.
    ReachSet<sets::Set> observe(const ObserveProblem &problem,
                                const alg::LinearObserve &alg = alg::FRadA{},
                                const alg::DiscreteLinearization &lin = {}) const;


    // Simulation ----------------------------------------------------------------------------------

    /// The trajectories from the rows of initial_state (N, n) under a constant input or the signal
    /// input_signal, at the times k*time_step; t_final is a multiple of the sampling
    /// time. With problem.with_output also the outputs y(k).
    Trajectory simulate(const SimulationProblem &problem) const;


    // Reachability --------------------------------------------------------------------------------

    /// The output sets of the reachable sets R of `problem`: time_point[k] the outputs at the
    /// states time_point[k], error[k] their errors (the
    /// states themselves and no error if alg.compute_output_set is off).
    ReachSet<> output_set(const ReachSet<> &R, const ReachProblem<> &problem,
                          const alg::DiscreteLinearization &alg) const;

    /// The set of the outputs y = g(x, u) over the states R and the inputs U, and its error:
    /// the outputs and the error that was added.
    std::pair<sets::Zonotope, sets::Zonotope>
    output_set(const sets::Zonotope &R, const std::optional<sets::Zonotope> &U,
               const alg::DiscreteLinearization &alg) const;

    /// The output sets of reachable polynomial zonotopes R: time_point[k] polynomial zonotopes,
    /// error[k] the zonotopes of their errors.
    ReachSet<sets::PolyZonotope> output_set(const ReachSet<sets::PolyZonotope> &R,
                                            const ReachProblem<sets::PolyZonotope> &problem,
                                            const alg::DiscreteLinearization &alg) const;

    /// The outputs over the polynomial zonotope R and the inputs U, and the error (a zonotope).
    std::pair<sets::PolyZonotope, sets::Zonotope>
    output_set(const sets::PolyZonotope &R, const std::optional<sets::Zonotope> &U,
               const alg::DiscreteLinearization &alg) const;

    /// The reachable states from problem.initial_set under problem.input_set at the times
    /// k*time_step: time_point, with the linearization errors in `error`, by the algorithm
    /// (alg::DiscreteLinearization or one of one's own); the outputs are output_set(R, ...).
    ReachSet<> reach(const ReachProblem<> &problem, const alg::ReachOf<NonlinearSysDT> &alg) const;

    /// The same with the algorithm named `name` (cora::choices("NonlinearSysDT.reach", "alg")) and
    /// its options by name.
    ReachSet<> reach(const ReachProblem<> &problem, std::string_view name,
                     const Options &options = {}) const;

    /// Refuses an algorithm that does not fit this system, at compile time.
    template <alg::DoesNotFit<alg::ReachOf<NonlinearSysDT>> AlgorithmThatDoesNotFitThisSystem>
    ReachSet<> reach(const ReachProblem<> &,
                     const AlgorithmThatDoesNotFitThisSystem &) const = delete;

    /// The reachable states from a polynomial zonotope, which stays one through every step (the
    /// errors are zonotopes), by the algorithm (alg::DiscreteLinearization or one of one's own).
    /// (Templates, so that a braced problem still means ReachProblem<>.)
    template <std::same_as<ReachProblem<sets::PolyZonotope>> P>
    ReachSet<sets::PolyZonotope>
    reach(const P &problem, const alg::ReachOf<NonlinearSysDT, sets::PolyZonotope> &alg) const;

    /// The same with the algorithm named `name` (cora::choices("NonlinearSysDT.reach", "alg")) and
    /// its options by name.
    template <std::same_as<ReachProblem<sets::PolyZonotope>> P>
    ReachSet<sets::PolyZonotope> reach(const P &problem, std::string_view name,
                                       const Options &options = {}) const;

    /// Refuses an algorithm that does not fit this system, at compile time.
    template <alg::DoesNotFit<alg::ReachOf<NonlinearSysDT, sets::PolyZonotope>>
                  AlgorithmThatDoesNotFitThisSystem>
    ReachSet<sets::PolyZonotope> reach(const ReachProblem<sets::PolyZonotope> &,
                                       const AlgorithmThatDoesNotFitThisSystem &) const = delete;

    /// The step from R with the input set U: linearized at the center
    /// of R; the set after the step, reduced, and the error that was added:
    /// auto [X, error] = sys.post(R, U, alg).
    std::pair<sets::Zonotope, sets::Zonotope> post(const sets::Zonotope &R,
                                                   const std::optional<sets::Zonotope> &U,
                                                   const alg::DiscreteLinearization &alg) const;

    /// The same step from a polynomial zonotope, which stays one; the error is a zonotope.
    std::pair<sets::PolyZonotope, sets::Zonotope> post(const sets::PolyZonotope &R,
                                                       const std::optional<sets::Zonotope> &U,
                                                       const alg::DiscreteLinearization &alg) const;

    /// The checks of the sets of the operation `op`: R one zonotope of the states, U one of the
    /// inputs.
    void validate_sets(const sets::Zonotope &R, const std::optional<sets::Zonotope> &U) const;

    /// The same checks with R one polynomial zonotope of the states.
    void validate_sets(const sets::PolyZonotope &R, const std::optional<sets::Zonotope> &U) const;


    // Conformance and identification --------------------------------------------------------------

    /// Reachset conformance synthesis: R0, U, W (added to the state)
    /// and V (added to the output) scaled so that the measured outputs lie in the reachable outputs
    /// of the system linearized along every test case; the centers stay.
    ConformResult conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                          const alg::Conform &alg = alg::ConformWhite{}) const;

    /// The same with the algorithm named `name` (cora::choices("NonlinearSysDT.conform", "alg"))
    /// and its options by name.
    ConformResult conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                          std::string_view name, const Options &options = {}) const;

    /// The same for an algorithm of one's own, whose run(sys, test_suite, problem) decides.
    ConformResult
    conform(const Trajectory &test_suite, const ReachProblem<> &problem,
            const alg::Algorithm<ConformResult(const NonlinearSysDT &, const Trajectory &,
                                               const ReachProblem<> &)> &alg) const;

    /// The general output model of `steps` time points of the system linearized along the run from
    /// x0 (n) under u ((m) or (K, m)): A, B, C, D as LinearSysDT::general_output_model of the
    /// Jacobians at the run, and the nominal run x (1, K + 1, n), y (1, K, r).
    GeneralOutputModel general_output_model(int64_t steps, const Tensor &x0,
                                            const std::optional<Tensor> &u = std::nullopt) const;

    /// The system x+ = Theta phi(x, u) fit to the states (and inputs) of trajectories, resampled
    /// at time_step (default: their mean step): the templates of basis, Theta by
    /// alg.
    static NonlinearSysDT identify(const Trajectory &trajectories,
                                   const alg::NonlinearIdentify &alg = alg::Dmd{},
                                   const IdentifyBasis &basis = {},
                                   std::optional<double> time_step = std::nullopt);

    /// The same with the algorithm named `name` (cora::choices("NonlinearSysDT.identify", "alg"))
    /// and its options by name.
    static NonlinearSysDT identify(const Trajectory &trajectories, std::string_view name,
                                   const IdentifyBasis &basis = {},
                                   std::optional<double> time_step = std::nullopt,
                                   const Options &options = {});

    /// The same for an algorithm of one's own, whose run(trajectories, basis, time_step) fits it.
    static NonlinearSysDT
    identify(const Trajectory &trajectories,
             const alg::Algorithm<NonlinearSysDT(const Trajectory &, const IdentifyBasis &,
                                                 std::optional<double>)> &alg,
             const IdentifyBasis &basis = {}, std::optional<double> time_step = std::nullopt);

  protected:
    // Implementation of DiscDynamics --------------------------------------------------------------

    int64_t dim_impl() const override { return state_.dim(); }
    int64_t input_dim_impl() const override { return state_.input_dim(); }
    int64_t output_dim_impl() const override { return output_.output_dim(); }
    Record record_impl() const override;
    Trajectory simulate_impl(const SimulationProblem &problem) const override;
};

/// The reach of a polynomial zonotope by an algorithm (see reach above).
template <>
ReachSet<sets::PolyZonotope>
NonlinearSysDT::reach(const ReachProblem<sets::PolyZonotope> &problem,
                      const alg::ReachOf<NonlinearSysDT, sets::PolyZonotope> &alg) const;
/// The reach of a polynomial zonotope by the name of an algorithm (see reach above).
template <>
ReachSet<sets::PolyZonotope> NonlinearSysDT::reach(const ReachProblem<sets::PolyZonotope> &problem,
                                                   std::string_view name,
                                                   const Options &options) const;

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
