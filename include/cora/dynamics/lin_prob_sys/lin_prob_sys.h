// lin_prob_sys - linear systems driven by white noise
//
//           x' = A x + B u + C w, w white noise of the covariance I
//
// The state of a run is Gaussian: its mean follows x' = A x + B u, and its covariance grows by the
// integral of the noise. The reachable sets are probabilistic zonotopes: a zonotope of the possible
// means, for every initial mean and every input u(t) of a set, and a covariance.
//
// Syntax:
//           LinProbSys sys(A);
//           LinProbSys sys(A, B);
//           LinProbSys sys(A, B, C);
//
// Inputs:
//           A - the system matrix (n, n)
//           B - the input matrix (n, m); optional, default: none, a system without inputs
//           C - the noise matrix (n, q); optional, default: the identity
//
// Outputs:
//           sys - the system
//
// See also: linear_sys.h, cora/sets/prob_zonotope/prob_zonotope.h
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Safety assessment for stochastic linear systems using
//        enclosing hulls of probability density functions", ECC 2009.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/linProbSys.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/lin_prob_sys/algorithms/exact_noise.h"
#include "cora/dynamics/lin_prob_sys/algorithms/prob_standard.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/options_by_name.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string_view>

namespace cora::dynamics {
// The results of its operations ------------------------------------------------------------------

/// One step of reach: the probabilistic zonotopes over the step and at its end.
struct ProbStep {
    /// The laws over the step: the confidence set of every one lies in that of this one.
    sets::ProbZonotope time_interval;
    /// The laws at the end of the step.
    sets::ProbZonotope time_point;
};


// The System --------------------------------------------------------------------------------------

/// The linear system x' = A x + B u + C w with white noise w.
class LinProbSys : public ContDynamics {
  private:
    // Data ----------------------------------------------------------------------------------------

    Tensor A_;                ///< the system matrix (n, n)
    std::optional<Tensor> B_; ///< the input matrix (n, m)
    Tensor C_;                ///< the noise matrix (n, q)

  public:
    // Construction --------------------------------------------------------------------------------

    /// The system x' = A x + B u + C w; without C the noise enters every state on its own.
    explicit LinProbSys(Tensor A, std::optional<Tensor> B = std::nullopt,
                        std::optional<Tensor> C = std::nullopt);


    // Basic ---------------------------------------------------------------------------------------

    /// The system matrix A (n, n).
    const Tensor &A() const noexcept { return A_; }

    /// The input matrix B (n, m), if the system has inputs.
    const std::optional<Tensor> &B() const noexcept { return B_; }

    /// The noise matrix C (n, q).
    const Tensor &C() const noexcept { return C_; }


    // Operations ----------------------------------------------------------------------------------

    /// The system x' = A x + B u of the means.
    LinearSys linear_sys() const;

    /// The covariance (n, n) that the noise adds over a time t: the integral of e^(A s) C C' e^(A'
    /// s).
    Tensor noise_covariance(double t) const;


    // Simulation ----------------------------------------------------------------------------------

    /// Runs from the points of the problem, sampled every alg.time_step: the law of the states at
    /// the sampling times is exact.
    Trajectory simulate(const SimulationProblem &problem, const alg::ExactNoise &alg,
                        Rng &rng) const;

    /// The simulate of every system, from a fresh Rng(kSeed).
    using Dynamics::simulate;

    /// simulate from `num_samples` random points of the laws of initial_set, a mean drawn from its
    /// zonotope, with constant random inputs of input_set.
    Trajectory simulate_random(const ReachProblem<sets::ProbZonotope> &problem, int64_t num_samples,
                               const alg::ExactNoise &alg, Rng &rng) const;

    /// The same from a fresh Rng(kSeed): the trajectories are the same at each call.
    Trajectory simulate_random(const ReachProblem<sets::ProbZonotope> &problem, int64_t num_samples,
                               const alg::ExactNoise &alg = {}) const;


    // Reachability --------------------------------------------------------------------------------

    /// The first step of reach from the laws R0 for the inputs U.
    ProbStep init_reach(const sets::ProbZonotope &R0, const std::optional<sets::Zonotope> &U,
                        const alg::ProbStandard &alg) const;

    /// The step after `step`.
    ProbStep post(const ProbStep &step, const std::optional<sets::Zonotope> &U,
                  const alg::ProbStandard &alg) const;

    /// The laws reachable from problem.initial_set for every input u(t) in problem.input_set.
    ReachSet<sets::ProbZonotope>
    reach(const ReachProblem<sets::ProbZonotope> &problem,
          const alg::ReachOf<LinProbSys, sets::ProbZonotope> &alg) const;

    /// The same with the algorithm named `name` (cora::choices("LinProbSys.reach", "alg")) and its
    /// options by name.
    ReachSet<sets::ProbZonotope> reach(const ReachProblem<sets::ProbZonotope> &problem,
                                       std::string_view name, const Options &options = {}) const;

    /// Refuses an algorithm that does not fit this system, at compile time.
    template <alg::DoesNotFit<alg::ReachOf<LinProbSys, sets::ProbZonotope>>
                  AlgorithmThatDoesNotFitThisSystem>
    ReachSet<sets::ProbZonotope> reach(const ReachProblem<sets::ProbZonotope> &,
                                       const AlgorithmThatDoesNotFitThisSystem &) const = delete;

  protected:
    // Implementation of ContDynamics --------------------------------------------------------------

    int64_t dim_impl() const override { return A_.size(0); }
    int64_t input_dim_impl() const override { return B_ ? B_->size(1) : 0; }
    int64_t output_dim_impl() const override { return A_.size(0); }
    Record record_impl() const override;
    Trajectory simulate_impl(const SimulationProblem &problem) const override;
    Tensor dynamics_impl(const Tensor &x, const std::optional<Tensor> &u) const override;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
