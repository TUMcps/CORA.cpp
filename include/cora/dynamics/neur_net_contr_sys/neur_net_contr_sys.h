// neur_net_contr_sys - the class of plants controlled by a neural network
//
//           x' = f(x, u_nn, u_ext),   u_nn(t) = N(x(k dt)) for k dt <= t < (k+1) dt
//
// The plant x' = f(x, u) takes its first m inputs u_nn from the network, evaluated at the state at
// the start of a control period of length dt and held constant over it, and the rest u_ext from an
// external input set. The closed loop is the plant extended by the held outputs as states with zero
// derivative, x_ext = (x, u_nn), whose inputs are the external ones; it is built from the plant's
// own expressions, no new dynamics. reach encloses the network per period over the current set
// together with its input, reaches the extended system from that set, and projects the set at the
// end of the period to x to start the next, on zonotopes or polynomial zonotopes. simulate holds
// the output over the period; verify simulates, then reaches, and splits the initial set
// recursively when the reach does not verify.
//
// Syntax:
//           NeurNetContrSys sys(plant, nn, dt);
//
// Inputs:
//           plant - the nonlinear system x' = f(x, u) of the plant; its first nn.output_dim()
//             inputs are controlled by the network, the others are external inputs
//           nn - the neural network, from the n states of the plant to the controlled inputs
//           dt - the control period, positive and finite
//
// Outputs:
//           sys - the plant controlled by the network, which is sampled every dt and whose output
//             is held constant over a period
//
// See also: nonlinear_sys.h, neural_network.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contDynamics/@neurNetContrSys/neurNetContrSys.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/specification/specification.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {
// The problem and the results ---------------------------------------------------------------------

/// A specification that holds on a time window; without a
/// time it holds on the whole horizon, with t0 = t1 at one instant.
struct TimedSpecification {
    /// The specification that the closed loop is checked against.
    specification::Specification spec;
    /// The time range of the specification, or the whole horizon.
    std::optional<std::pair<double, double>> time = std::nullopt;
};

/// The specifications of a problem: all of them must hold.
using TimedSpecifications = std::vector<TimedSpecification>;

/// The options of reach: the algorithm of the plant and those of the network.
struct ClosedLoopOptions {
    /// The options of the plant's reachability algorithm.
    alg::Linearization plant;
    /// The options of the neural network's reachability algorithm.
    nn::NnOptions nn;
};

/// The verdict of verify: a violating simulation that the reach from its start
/// confirms is FALSIFIED.
enum class Verdict {
    /// The specification holds for every reachable state.
    verified,
    /// A trajectory violates the specification.
    falsified,
    /// Neither could be shown.
    unknown,
};

/// The verdict of the closed loop, with the evidence for it.
struct ClosedLoopVerdict {
    /// Whether the specification is verified, falsified or unknown.
    Verdict verdict = Verdict::unknown;
    int pieces_reached = 0;  ///< the pieces of the split initial set that were reached
    int pieces_verified = 0; ///< the leaves of the split that verified
    int max_splits = 0;      ///< the most splits along the way to a leaf, or to the failed piece
    std::vector<sets::Interval> verified_pieces; ///< the boxes of the leaves that verified (none
                                                 ///< if the whole set verified)
    std::optional<Tensor> violating_start;       ///< the start (n) of the confirmed violating run
    double violation_time = 0;                   ///< when it first violates the specification
    std::optional<Tensor> violating_state;       ///< its state (n) then
    int simulations = 0;                         ///< the number of simulated runs
    double time_reached = 0;                     ///< the time up to which the reach was computed
    bool exploded = false;                       ///< the reach stopped because its sets exploded
    bool violated = false;                       ///< the reach stopped at a step that violates
};

/// The recursive splitting of verify: the box of the initial set is cut where
/// radius times network sensitivity is largest, every piece reached on its own, split at most
/// depth - 1 times (the whole set counts as one level); a piece that still fails gives UNKNOWN.
struct VerifySplit {
    /// Where a piece is cut: by the largest radius times network sensitivity, or by the
    /// dimension whose radius is largest relative to that of the initial set (CORA.cpp only: it
    /// shrinks every dimension, which a constraint on the velocities of Docking needs).
    enum class Rule {
        /// Split by the input of largest sensitivity.
        sensitivity,
        /// Split by the widest input.
        widest,
    };
    int depth = 0;       ///< splitR0; 0 and 1 reach the whole set only
    int max_threads = 8; ///< the pieces run on at most this many threads
    /// The rule that picks the input to split.
    Rule rule = Rule::sensitivity;
};


// The system --------------------------------------------------------------------------------------

/// A plant controlled by a neural network that is sampled every dt.
class NeurNetContrSys : public Dynamics {
  private:
    // Data ----------------------------------------------------------------------------------------

    NonlinearSys plant_;       ///< the plant x' = f(x, u)
    nn::NeuralNetwork nn_;     ///< the network that gives the first inputs of the plant
    double dt_;                ///< the control period: the network output is held over it
    NonlinearSys closed_loop_; ///< the plant extended by the held network outputs as states with
                               ///< zero derivative

  public:
    // Construction --------------------------------------------------------------------------------

    /// The plant, its first nn.output_dim() inputs controlled by the network, sampled every dt.
    NeurNetContrSys(NonlinearSys plant, nn::NeuralNetwork nn, double dt);


    // Basic ---------------------------------------------------------------------------------------

    /// The number of control inputs, the outputs of the network.
    int64_t num_controls() const { return nn_.output_dim(); }

    /// The number of external inputs, the plant inputs the network does not set.
    int64_t num_external_inputs() const { return plant_.input_dim() - nn_.output_dim(); }

    /// The sampling time dt of the controller.
    double dt() const { return dt_; }

    /// The plant, a nonlinear system.
    const NonlinearSys &plant() const { return plant_; }

    /// The neural network controller.
    const nn::NeuralNetwork &network() const { return nn_; }
    /// The extended system (x, u_nn) with the external inputs.
    const NonlinearSys &closed_loop() const { return closed_loop_; }


    // Operations ----------------------------------------------------------------------------------

    /// The pieces of the split of X0 (the first `levels` levels of the recursive
    /// split of verify, without reaching): the 2^levels boxes that cover X0, each cut at the
    /// dimension that split_dimension picks for it. Exposed for the coverage test.
    std::vector<sets::Interval> split_pieces(const sets::Interval &box, int levels) const;
    /// The dimension verify cuts a box at: the largest radius times mean(abs(sensitivity), 1) at
    /// the center, the first on ties.
    int64_t split_dimension(const sets::Interval &box) const;


    // Simulation ----------------------------------------------------------------------------------

    using Dynamics::simulate;

    /// The runs from the points x0 (N, n) with a constant external input u (N, n_ext) or (n_ext)
    /// per run, sampled every time_step (at most dt) with the network output held over a period.
    Trajectory simulate(const Tensor &x0, const std::optional<Tensor> &u, double t_final,
                        double time_step) const;

    /// simulate from `num_samples` random points of X0, the first fraction_vertices of them
    /// corners, each with a constant random external input of U.
    Trajectory simulate_random(const sets::Zonotope &X0, const std::optional<sets::Zonotope> &U,
                               double t_final, double time_step, int64_t num_samples,
                               double fraction_vertices, Rng &rng) const;

    /// The same from a fresh Rng(kSeed): the runs are the same at each call.
    Trajectory simulate_random(const sets::Zonotope &X0, const std::optional<sets::Zonotope> &U,
                               double t_final, double time_step, int64_t num_samples,
                               double fraction_vertices) const;


    // Reachability --------------------------------------------------------------------------------

    /// The reachable sets from X0 with the external input set U (none: no external input) up to
    /// t_final, on zonotopes or on polynomial zonotopes.
    ReachSet<sets::Zonotope>
    reach(const sets::Zonotope &X0, const std::optional<sets::Zonotope> &U, double t_final,
          const ClosedLoopOptions &options,
          const std::optional<TimedSpecification> &spec = std::nullopt) const;

    /// The reachable sets of the closed loop from a polynomial zonotope of initial states.
    ReachSet<sets::PolyZonotope>
    reach(const sets::PolyZonotope &X0, const std::optional<sets::Zonotope> &U, double t_final,
          const ClosedLoopOptions &options,
          const std::optional<TimedSpecification> &spec = std::nullopt) const;

    /// The same with several specifications, each on its own window; the run stops at the first
    /// step that violates one.
    ReachSet<sets::Zonotope> reach(const sets::Zonotope &X0, const std::optional<sets::Zonotope> &U,
                                   double t_final, const ClosedLoopOptions &options,
                                   const TimedSpecifications &specs) const;

    /// The reachable sets of the closed loop from a polynomial zonotope, with several
    /// specifications.
    ReachSet<sets::PolyZonotope> reach(const sets::PolyZonotope &X0,
                                       const std::optional<sets::Zonotope> &U, double t_final,
                                       const ClosedLoopOptions &options,
                                       const TimedSpecifications &specs) const;


    // Verification --------------------------------------------------------------------------------

    /// Random simulations, a violating one is reached from its start (FALSIFIED if
    /// that reach does not verify), else the whole set is reached with the specifications, and
    /// split as `split` says if that does not verify (VERIFIED if every piece does).
    ClosedLoopVerdict verify(const sets::PolyZonotope &X0, const std::optional<sets::Zonotope> &U,
                             double t_final, const ClosedLoopOptions &options,
                             const TimedSpecifications &specs, int64_t num_samples, Rng &rng,
                             const VerifySplit &split = {}) const;

    /// The same from a fresh Rng(kSeed): the runs are the same at each call.
    ClosedLoopVerdict verify(const sets::PolyZonotope &X0, const std::optional<sets::Zonotope> &U,
                             double t_final, const ClosedLoopOptions &options,
                             const TimedSpecifications &specs, int64_t num_samples,
                             const VerifySplit &split = {}) const;

    /// Verifies a specification of the closed loop from a zonotope of initial states.
    ClosedLoopVerdict verify(const sets::Zonotope &X0, const std::optional<sets::Zonotope> &U,
                             double t_final, const ClosedLoopOptions &options,
                             const TimedSpecifications &specs, int64_t num_samples, Rng &rng,
                             const VerifySplit &split = {}) const;

    /// The same from a fresh Rng(kSeed): the runs are the same at each call.
    ClosedLoopVerdict verify(const sets::Zonotope &X0, const std::optional<sets::Zonotope> &U,
                             double t_final, const ClosedLoopOptions &options,
                             const TimedSpecifications &specs, int64_t num_samples,
                             const VerifySplit &split = {}) const;

    /// Verifies a specification of the closed loop from a polynomial zonotope of initial states.
    ClosedLoopVerdict verify(const sets::PolyZonotope &X0, const std::optional<sets::Zonotope> &U,
                             double t_final, const ClosedLoopOptions &options,
                             const TimedSpecification &spec, int64_t num_samples, Rng &rng,
                             const VerifySplit &split = {}) const;

    /// The same from a fresh Rng(kSeed): the runs are the same at each call.
    ClosedLoopVerdict verify(const sets::PolyZonotope &X0, const std::optional<sets::Zonotope> &U,
                             double t_final, const ClosedLoopOptions &options,
                             const TimedSpecification &spec, int64_t num_samples,
                             const VerifySplit &split = {}) const;

    /// Verifies a specification of the closed loop, with its own options.
    ClosedLoopVerdict verify(const sets::Zonotope &X0, const std::optional<sets::Zonotope> &U,
                             double t_final, const ClosedLoopOptions &options,
                             const TimedSpecification &spec, int64_t num_samples, Rng &rng,
                             const VerifySplit &split = {}) const;

    /// The same from a fresh Rng(kSeed): the runs are the same at each call.
    ClosedLoopVerdict verify(const sets::Zonotope &X0, const std::optional<sets::Zonotope> &U,
                             double t_final, const ClosedLoopOptions &options,
                             const TimedSpecification &spec, int64_t num_samples,
                             const VerifySplit &split = {}) const;

  protected:
    // Implementation of Dynamics ------------------------------------------------------------------

    /// The number n of states of the plant.
    int64_t dim_impl() const override { return plant_.dim(); }
    /// The external inputs, the plant inputs the network does not set.
    int64_t input_dim_impl() const override { return num_external_inputs(); }
    /// The outputs are the states of the plant.
    int64_t output_dim_impl() const override { return plant_.dim(); }
    Record record_impl() const override;
    /// The runs of simulate sampled every control period dt, under the constant problem.input.
    Trajectory simulate_impl(const SimulationProblem &problem) const override;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
