// linear_arx - the class of linear ARX models
//
//           y(k) = sum_{i=1}^{p} A_i y(k-i) + sum_{i=0}^{p} B_i u(k-i)
//
// The outputs of the last p time points and the inputs of the last p + 1 (the current one included)
// give the next output: A_bar (p, q, q) holds A_1..A_p, B_bar (p + 1, q, m) holds B_0..B_p. The
// first p outputs of a run are given. simulate, general_output_model and reach run all M runs at
// once on the device of the matrices; reach is exact (the general output model of the outputs [1],
// every input set independent) and, on torch, differentiable. Raises
// Error::wrong_input_in_constructor if A_bar is not (p, q, q) with p >= 1, B_bar is not (p + 1, q,
// m) with m >= 1, or time_step is not positive and finite.
//
// Syntax:
//           LinearARX sys(A_bar, B_bar, time_step);
//
// Inputs:
//           A_bar - the output matrices A_1..A_p, one per lag (p, q, q)
//           B_bar - the input matrices B_0..B_p, one per lag (p + 1, q, m)
//           time_step - the sampling time, positive and finite
//
// Outputs:
//           sys - the model y(k) = sum_{i=1}^{p} A_i y(k-i) + sum_{i=0}^{p} B_i u(k-i)
//
// See also: cora/dynamics/linear_sys_dt/linear_sys_dt.h,
//           cora/dynamics/nonlinear_arx/nonlinear_arx.h
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachability analysis of ARMAX models", CDC 2023,
//        pp. 7027-7034.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   08-December-2026
// Reviewed:      01-December-2026 (Tobias Ladner)

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearARX/linearARX.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/algorithms/conform.h"
#include "cora/dynamics/dynamics/algorithms/conform_white.h"
#include "cora/dynamics/dynamics/algorithms/linear_identify.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/options_by_name.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cstdint>
#include <optional>
#include <string_view>

namespace cora::dynamics {

/// The linear ARX model y(k) = sum_i A_i y(k-i) + sum_i B_i u(k-i).
class LinearARX : public DiscDynamics {
  private:
    // Data ----------------------------------------------------------------------------------------

    Tensor A_bar_; ///< the output matrices A_1..A_p (p, q, q)
    Tensor B_bar_; ///< the input matrices B_0..B_p (p + 1, q, m)

  public:
    // Construction --------------------------------------------------------------------------------

    /// The model of the output matrices A_bar (p, q, q), the input matrices B_bar (p + 1, q, m)
    /// and the sampling time.
    LinearARX(Tensor A_bar, Tensor B_bar, double time_step);


    // Basic ---------------------------------------------------------------------------------------

    /// The output matrices A-bar of the state-space form.
    const Tensor &A_bar() const noexcept { return A_bar_; }

    /// The input matrices B-bar of the state-space form.
    const Tensor &B_bar() const noexcept { return B_bar_; }

    /// The order p of the model.
    int64_t order() const { return A_bar_.shape()[0]; }


    // Simulation ----------------------------------------------------------------------------------

    using Dynamics::simulate;

    /// Runs from the first p outputs y0 (M, p, q) (or (p, q)) over t_final / time_step steps under
    /// the inputs u: one vector, (K, m) or (M, K, m), K = steps + 1 (steps if B_0 = 0). The runs
    /// as a Trajectory with u and y.
    Trajectory simulate(const Tensor &y0, double t_final,
                        const std::optional<Tensor> &u = std::nullopt) const;


    // Reachability --------------------------------------------------------------------------------

    /// The reachable outputs at the multiples of the sampling time, in time_point:
    /// from the window problem.initial_set of the first p outputs (p q) under u_nom + U, the noise
    /// V entering as an input with B_0 = I. Exact.
    ReachSet<> reach(const ReachProblem<> &problem) const;


    // Conformance and identification --------------------------------------------------------------

    /// Reachset conformance synthesis (white box): R0 (the window, p q) and U (V,
    /// entering as B_0 = I) scaled and moved so that the measured outputs of the test suite lie in
    /// the reachable outputs from its first p outputs; the options as LinearSysDT::conform.
    ConformResult conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                          const alg::Conform &alg = alg::ConformWhite{}) const;

    /// The same with the algorithm named `name` (cora::choices("LinearARX.conform", "alg")) and its
    /// options by name.
    ConformResult conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                          std::string_view name, const Options &options = {}) const;

    /// The same for an algorithm of one's own, whose run(sys, test_suite, problem) decides.
    ConformResult conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                          const alg::Algorithm<ConformResult(const LinearARX &, const Trajectory &,
                                                             const ReachProblem<> &)> &alg) const;

    /// The general output model of `steps` time points: C (K, q, p q) maps the window of the
    /// first p outputs, D (K, K, q, m) the inputs; A, B the same for the window of the last p
    /// outputs (zero before step p - 1). Given y0 (M, p, q) and u (M, K, m), the nominal outputs.
    GeneralOutputModel general_output_model(int64_t steps,
                                            const std::optional<Tensor> &y0 = std::nullopt,
                                            const std::optional<Tensor> &u = std::nullopt) const;

    /// The model of order p fit to the outputs (else the states) of trajectories, resampled at
    /// time_step (default: their mean step).
    static LinearARX identify(const Trajectory &trajectories, const alg::LinearIdentify &alg,
                              int64_t order = 2, std::optional<double> time_step = std::nullopt);

    /// The same with the algorithm named `name` (cora::choices("LinearARX.identify", "alg")) and
    /// its options by name.
    static LinearARX identify(const Trajectory &trajectories, std::string_view name,
                              int64_t order = 2, std::optional<double> time_step = std::nullopt,
                              const Options &options = {});

    /// The same for an algorithm of one's own, whose run(trajectories, order, time_step) fits it.
    static LinearARX identify(
        const Trajectory &trajectories,
        const alg::Algorithm<LinearARX(const Trajectory &, int64_t, std::optional<double>)> &alg,
        int64_t order = 2, std::optional<double> time_step = std::nullopt);

    /// Reachset conformance checking: whether every measured output lies in its reachable set.
    ConformCheck isconform(const Trajectory &test_suite, const ReachProblem<> &problem,
                           Tol tol = std::nullopt) const;

  protected:
    // Implementation of DiscDynamics --------------------------------------------------------------

    /// The window p q of outputs.
    int64_t dim_impl() const override { return order() * output_dim(); }
    int64_t input_dim_impl() const override { return B_bar_.shape()[2]; }
    /// The number q of outputs.
    int64_t output_dim_impl() const override { return A_bar_.shape()[1]; }
    Record record_impl() const override;
    /// The runs from the window problem.initial_state, as simulate(y0, t_final, u).
    Trajectory simulate_impl(const SimulationProblem &problem) const override;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
