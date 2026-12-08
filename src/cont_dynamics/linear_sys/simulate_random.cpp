// simulate_random - the exact trajectories of x' = A x + B u from random points of a set
//
// N points are drawn from the initial set; if the problem has an input set, N inputs are drawn from
// it and held constant along the trajectories. Then simulate computes the trajectories from them.
// Without an input set there is no input. Raises Error::wrong_value if there is no initial set or
// points < 1, and the errors of simulate.
//
// Syntax:
//           Trajectory T = sys.simulate_random(problem, alg, points, rng);
//
// Inputs:
//           sys - a linear system
//           problem - the problem:
//             initial_set - the set the start points are drawn from, any set of dimension n
//               (required)
//             input_set - the set the constant inputs are drawn from, any set of dimension m (needs
//               B), or none
//             t_final - the time horizon, positive and finite
//           alg - alg::Exact with its time_step, the sampling step, positive
//           points - the number N of trajectories, at least 1
//           rng - the random generator; a seed makes the points repeatable
//
// Outputs:
//           T - the N trajectories, as returned by simulate
//
// See also: simulate, ContSet::rand_point

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/simulateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/linear_simulate.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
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

/// Raises if the inputs of LinearSys::simulate_random are wrong.
void aux_check_inputs(const RandomSimulationProblem &problem, int64_t points) {
    if (!(problem.initial_set.has_value())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("simulate_random: the problem needs an initial_set"));
    }
    if (!(points >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "simulate_random: needs at least one point, got " + std::to_string(points));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory LinearSys::simulate_random(const RandomSimulationProblem &problem,
                                      const alg::LinearSimulate &alg, int64_t points,
                                      Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, points);
    }

    // 1. the points as the rows (N, n) of the simulation
    const Tensor x0 = (*problem.initial_set)->rand_point(points, rng);
    // 2. the input points
    std::optional<Tensor> u;
    // 3. drawn from the input set, if given
    if (problem.input_set) {
        u = (*problem.input_set)->rand_point(points, rng);
    }
    // 4. the simulation from the random points
    return simulate({.initial_state = x0, .input = u, .t_final = problem.t_final}, alg);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
