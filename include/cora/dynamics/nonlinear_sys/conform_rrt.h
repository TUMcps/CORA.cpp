// conform_rrt - reachset conformance of a continuous-time nonlinear system to reference states
//
// isconform_rrt checks whether the reachable sets of every test case hold the states of a reference
// model at the sample times; conform_rrt enlarges the input set U until they do: where a state
// leaves the box of a set below (above), U grows by increment[i] downward (upward) in the input
// increment_index[i] of that state dimension i [1]. The reference states are the test suite, e.g.
// simulate_random of the reference model by alg::RandomRrt within these sets.
//
// Syntax:
//           ConformCheck c = isconform_rrt(sys, suite, problem, options);
//           ConformResult r = conform_rrt(sys, suite, problem, options);
//
// Inputs:
//           sys - the abstract model
//           suite - x (M, S, K, n) reference states of M cases and S realizations at K sample
//             times, u (M, K or K - 1, m) the inputs of the cases, and its time_step
//           problem - initial_set R0 and input_set U
//           options - see ConformRrtOptions
//
// Outputs:
//           c - whether every state lies in its set, the deviations x - center (M, S, K, n) and
//             the flags (M, S, K)
//           r - problem with the enlarged input_set; scaling the enlargements per input, cost the
//             width added to U, feasible false after max_iterations
//
// See also: isconform, falsify
//
// References:
//    [1] H. Roehm, J. Oehlerking, M. Woehrle, M. Althoff. "Reachset conformance testing of hybrid
//        automata", HSCC 2016.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/private/priv_conform_RRT.m
// CORA: contDynamics/@contDynamics/private/priv_isconform_RRT.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"

#include <cstdint>
#include <vector>

namespace cora::dynamics {

/// The options of isconform_rrt and conform_rrt.
struct ConformRrtOptions {
    /// The reach of the sets; its time_step is the sample time over time_step_divider (unread).
    alg::Linearization reach{};
    int time_step_divider = 1;       ///< the reachability steps per sample time
    int post_processing_order = 1;   ///< the sets at the sample times are reduced to this order
    std::vector<double> increment{}; ///< conform: the enlargement per state dimension
    std::vector<int64_t> increment_index{}; ///< conform: the input that each state enlarges
    int max_iterations = 100;               ///< conform: the most enlargements
};

/// Whether every reference state lies in the reachable set of its case and time.
ConformCheck isconform_rrt(const NonlinearSys &sys, const Trajectory &suite,
                           const ReachProblem<> &problem, const ConformRrtOptions &options = {});

/// The input set enlarged until the reachable sets hold every reference state.
ConformResult conform_rrt(const NonlinearSys &sys, const Trajectory &suite,
                          const ReachProblem<> &problem, const ConformRrtOptions &options);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
