// simulate_random - trajectories of a nonlinear system from random start points
//
// Draws `points` random start points from the initial set and, for a system with inputs, one random
// constant input per trajectory from the input set, and simulates them as simulate does.
//
// Raises Error::wrong_value if the problem has no initial_set or points < 1; Error::not_supported
// if the system has no inputs but an input_set is given; Error::dimension_mismatch if the input_set
// has another dimension than m.
//
// Syntax:
//           traj = sys.simulate_random(problem, alg, points, rng);
//           traj = sys.simulate_random(problem, custom, points, rng);
//           traj = sys.simulate_random(problem, name, points, rng);
//           traj = sys.simulate_random(problem, name, points, rng, options);
//
// Inputs:
//           sys - a nonlinear system with n states and m inputs
//           problem - the problem: initial_set is a set of any class and dimension n; input_set is
//             a set of dimension m, none for a system without inputs; t_final is the time horizon,
//             positive and finite
//           alg - alg::RungeKutta4, as for simulate
//           points - the number of trajectories, at least 1
//           rng - the random number generator that draws the points, so that a run is repeatable
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           traj - one trajectory per random start point, as simulate returns them
//
// See also: simulate, ContSet::rand_point

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/simulateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/algorithm.h"
#include "cora/cont_dynamics/algorithms/nonlinear_simulate.h"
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

/// Raises if the inputs of NonlinearSys::simulate_random with an algorithm of one's own are wrong.
void aux_check_inputs(const RandomSimulationProblem &problem, int64_t points, int64_t m,
                      const alg::AlgorithmOf<Trajectory, NonlinearSys, SimulationProblem> &alg) {
    aux_check_inputs(problem, points, m);
    validate_options(alg);
}

/// The simulation problem from `points` random points of the initial set, with as many random
/// inputs of the input set if the system has inputs.
SimulationProblem aux_sampled_problem(const RandomSimulationProblem &problem, int64_t points,
                                      int64_t m, Rng &rng) {
    const Tensor x0 = (*problem.initial_set)->rand_point(points, rng);
    std::optional<Tensor> u;
    if (m > 0) {
        u = (*problem.input_set)->rand_point(points, rng);
    }
    return {.initial_state = x0, .input = u, .t_final = problem.t_final};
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

    // 1. the simulation from random points of the sets
    const SimulationProblem sampled = aux_sampled_problem(problem, points, m_, rng);
    // 2. the trajectories
    return simulate(sampled, alg);
}


// An algorithm of one's own -----------------------------------------------------------------------

Trajectory NonlinearSys::simulate_random(
    const RandomSimulationProblem &problem,
    const alg::AlgorithmOf<Trajectory, NonlinearSys, SimulationProblem> &alg, int64_t points,
    Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, points, m_, alg);
    }

    // 1. the simulation from random points of the sets
    const SimulationProblem sampled = aux_sampled_problem(problem, points, m_, rng);
    // 2. the trajectories, computed by the algorithm of the user
    return simulate(sampled, alg);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
