// simulate - the probabilities of the states and inputs of a Markov chain over time
//
// In every step the states change by the matrix of their input. Then the input of every state
// changes: input i follows j with the weight l_i / ((i - j)^2 + gamma), where l is the distribution
// free_inputs cut to the limits of the state, and what is cut goes to the next lower input. Order
// the inputs from the one that is always allowed, such as braking, upwards.
//
// Syntax:
//           MarkovDistributions P = chain.simulate(problem);
//
// Inputs:
//           chain - a Markov chain of N cells and m inputs
//           problem - the problem:
//             initial_probability - the probability of the states at the start (N + 1)
//             initial_inputs - that of the inputs in the first step (m)
//             free_inputs - the distribution of the inputs aimed at (m); default: uniform
//             input_limits - the largest shares (N + 1, m) or (steps, N + 1, m); default: 1
//             gamma - how freely the inputs change, positive; default: 0.2
//             steps - the number of steps, at least 1
//
// Outputs:
//           P.time_point - the probabilities (N + 1, m) at the start and at the end of every step
//           P.time_interval - the mean over every step (N + 1, m)
//
// See also: joint, marginal, mean_along, follow
//
// References:
//    [1] M. Althoff. "Reachability analysis and its application to the safety assessment of
//        autonomous cars", Dissertation, TU Muenchen, 2010, chapters 4 and 5.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/simulation.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/get.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/set.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_driving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_inputDist.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_inputDistOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_drivingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDriving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDrivingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_freeDriving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_freeDrivingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_combine.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_combineOptimized.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/markov_chain/private/priv.h"

#include <cstdint>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

MarkovDistributions MarkovChain::simulate(const MarkovProblem &problem) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_problem(problem, *this);
    }

    // 1. the matrices of the inputs and the weights of their change
    const DriveMaps maps = priv_drive_maps(*this, problem.gamma);
    // 2. the start: every state with the same distribution of the inputs
    MarkovDistributions P;
    P.time_point.push_back(
        problem.initial_probability.expand_dims(1).matmul(problem.initial_inputs.expand_dims(0)));
    // 3. the steps of the states, then of the inputs
    for (int64_t k = 0; k < problem.steps; ++k) {
        const Tensor p = P.time_point.back();
        const DriveStep step =
            priv_drive_step(maps, p, priv_free_inputs(problem, p), priv_limits(problem, k));
        P.time_interval.push_back(step.over);
        P.time_point.push_back(step.end);
    }
    // 4. result
    return P;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
