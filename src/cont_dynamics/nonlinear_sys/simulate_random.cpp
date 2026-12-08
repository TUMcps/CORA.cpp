// simulate_random - trajectories of a nonlinear system from random start points
//
// Draws `points` random start points from the initial set and, for a system with inputs, one random
// constant input per trajectory from the input set, and simulates them as simulate does.
//
// Error::wrong_value is raised if the problem has no initial_set or points < 1;
// Error::not_supported if the system has no inputs but an input_set is given;
// Error::dimension_mismatch if the input_set has another dimension than m (with input checks on).
//
// Syntax:
//           traj = sys.simulate_random(problem, alg, points, rng);
//
// Inputs:
//           sys - a nonlinear system with n states and m inputs
//           problem - the problem: initial_set is a set of any class and dimension n; input_set is
//             a set of dimension m, none for a system without inputs; t_final is the time horizon,
//             positive and finite
//           alg - alg::RungeKutta4, as for simulate
//           points - the number of trajectories, at least 1
//           rng - the random number generator that draws the points, so that a run is repeatable
//
// Outputs:
//           traj - one trajectory per random start point, as simulate returns them
//
// See also: simulate, ContSet::rand_point

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/simulateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/cont_set/cont_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSys::simulate_random are wrong.
void aux_check_inputs(const RandomSimulationProblem &problem, int64_t points, int64_t m) {
    if (!(problem.initial_set.has_value())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("simulate_random: the problem needs an initial_set"));
    }
    if (!(points >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "simulate_random: needs at least one point, got " + std::to_string(points));
    }
    if (!(m > 0 || !problem.input_set)) {
        CORA_FAIL(Error::not_supported,
                  std::string("simulate_random: the system has no inputs; leave input_set empty"));
    }
    if (!(m == 0 || (problem.input_set && (*problem.input_set)->dim() == m))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "simulate_random: the input_set must be a set of the " + std::to_string(m) +
                      " inputs");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory NonlinearSys::simulate_random(const RandomSimulationProblem &problem,
                                         const alg::NonlinearSimulate &alg, int64_t points,
                                         Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, points, m_);
    }

    // 1. the start points as rows (N, n)
    const Tensor x0 = (*problem.initial_set)->rand_point(points, rng);
    // 2. the input of each trajectory: none
    std::optional<Tensor> u;
    // 3. or one constant input per trajectory, from the input set
    if (m_ > 0) {
        u = (*problem.input_set)->rand_point(points, rng);
    }
    // 4. the simulation from them
    return simulate({.initial_state = x0, .input = u, .t_final = problem.t_final}, alg);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
