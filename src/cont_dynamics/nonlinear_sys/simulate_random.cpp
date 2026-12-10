// simulate_random - trajectories of a nonlinear system from random start points
//
// Draws `num_samples` random start points from the initial set and, for a system with inputs, one
// random constant input per trajectory from the input set, and simulates them as simulate does.
// The problem is the one reach takes, so one problem serves both; fields that a simulation does
// not use are refused.
//
// Raises Error::wrong_value if the problem has no initial_set or num_samples < 1;
// Error::not_supported if the system has no inputs but an input_set is given, or the problem sets a
// field that is not used; Error::dimension_mismatch if the input_set has another dimension than m.
//
// Syntax:
//           traj = sys.simulate_random(problem, alg, num_samples, rng);
//           traj = sys.simulate_random(problem, alg, num_samples);
//           traj = sys.simulate_random(problem, num_samples, rng);
//           traj = sys.simulate_random(problem, num_samples);
//           traj = sys.simulate_random(problem, custom, num_samples, rng);
//           traj = sys.simulate_random(problem, custom, num_samples);
//           traj = sys.simulate_random(problem, name, num_samples, rng);
//           traj = sys.simulate_random(problem, name, num_samples, rng, options);
//
// Inputs:
//           sys - a nonlinear system with n states and m inputs
//           problem - the problem of reach: initial_set is a set of any class and dimension n;
//             input_set is a zonotope of dimension m, none for a system without inputs; t_final is
//             the time horizon, positive and finite
//           alg - alg::RungeKutta4, as for simulate; its time_step left at 0 is t_final / 100, so
//             100 samples over the horizon
//           num_samples - the number of trajectories, at least 1
//           rng - the random number generator that draws the points, whose stream the draws
//             continue, optional (default: a fresh Rng(kSeed)), so a call without one repeats
//           name - the name of a registered algorithm (cora::choices), with its options by name
//           options - the options of the algorithm of that name, optional
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           traj - one trajectory per random start point, as simulate returns them
//
// See also: simulate, ContSet::rand_point

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/simulateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/algorithm.h"
#include "cora/cont_dynamics/algorithms/nonlinear_simulate.h"
#include "cora/cont_dynamics/algorithms/runge_kutta4.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The simulation with the draws of a fresh generator Rng(kSeed): the same at each call.
template <class Alg>
Trajectory aux_seeded(const NonlinearSys &sys, const ReachProblem<sets::Set> &problem,
                      const Alg &alg, int64_t num_samples) {
    Rng rng(kSeed);
    return sys.simulate_random(problem, alg, num_samples, rng);
}

/// The simulation with the default algorithm, sampled every t_final / 100.
Trajectory aux_default_algorithm(const NonlinearSys &sys, const ReachProblem<sets::Set> &problem,
                                 int64_t num_samples, Rng &rng) {
    return sys.simulate_random(problem, alg::NonlinearSimulate{alg::RungeKutta4{}}, num_samples,
                               rng);
}

/// The simulation with the default algorithm and the draws of a fresh generator.
Trajectory aux_default_seeded(const NonlinearSys &sys, const ReachProblem<sets::Set> &problem,
                              int64_t num_samples) {
    Rng rng(kSeed);
    return aux_default_algorithm(sys, problem, num_samples, rng);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSys::simulate_random are wrong.
void aux_check_inputs(const ReachProblem<sets::Set> &problem, int64_t num_samples, int64_t m) {
    if (!(problem.initial_set.has_value())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("simulate_random: the problem needs an initial_set"));
    }
    if (!(num_samples >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "simulate_random: needs at least one sample, got " + std::to_string(num_samples));
    }
    if (!(m > 0 || !problem.input_set)) {
        CORA_FAIL(Error::not_supported,
                  std::string("simulate_random: the system has no inputs; leave input_set empty"));
    }
    if (!(m == 0 || (problem.input_set && problem.input_set->dim() == m))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "simulate_random: the input_set must be a set of the " + std::to_string(m) +
                      " inputs");
    }
    // a field that a simulation does not use would be ignored without a word
    reject_unused("simulate_random", problem, Uses::nothing);
}

/// Raises if the inputs of NonlinearSys::simulate_random with an algorithm of one's own are wrong.
void aux_check_inputs(const ReachProblem<sets::Set> &problem, int64_t num_samples, int64_t m,
                      const alg::AlgorithmOf<Trajectory, NonlinearSys, SimulationProblem> &alg) {
    aux_check_inputs(problem, num_samples, m);
    validate_options(alg);
}

/// The simulation problem from `num_samples` random points of the initial set, with as many random
/// inputs of the input set if the system has inputs.
SimulationProblem aux_sampled_problem(const ReachProblem<sets::Set> &problem, int64_t num_samples,
                                      int64_t m, Rng &rng) {
    const Tensor x0 = (*problem.initial_set)->rand_point(num_samples, rng);
    std::optional<Tensor> u;
    if (m > 0) {
        u = problem.input_set->rand_point(num_samples, rng);
    }
    return {.initial_state = x0, .input = u, .t_final = problem.t_final};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory NonlinearSys::simulate_random(const ReachProblem<sets::Set> &problem,
                                         const alg::NonlinearSimulate &alg, int64_t num_samples,
                                         Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, num_samples, m_);
    }

    // 1. the simulation from random points of the sets
    const SimulationProblem sampled = aux_sampled_problem(problem, num_samples, m_, rng);
    // 2. the trajectories, sampled every t_final / 100 unless the algorithm says otherwise
    return simulate(sampled, with_default_time_step(alg, problem.t_final));
}

Trajectory NonlinearSys::simulate_random(const ReachProblem<sets::Set> &problem,
                                         const alg::NonlinearSimulate &alg,
                                         int64_t num_samples) const {
    // 1. the trajectories of a fresh generator
    return aux_seeded(*this, problem, alg, num_samples);
}

Trajectory NonlinearSys::simulate_random(const ReachProblem<sets::Set> &problem,
                                         int64_t num_samples, Rng &rng) const {
    // 1. the trajectories of the default algorithm
    return aux_default_algorithm(*this, problem, num_samples, rng);
}

Trajectory NonlinearSys::simulate_random(const ReachProblem<sets::Set> &problem,
                                         int64_t num_samples) const {
    // 1. the trajectories of the default algorithm and a fresh generator
    return aux_default_seeded(*this, problem, num_samples);
}


// An algorithm of one's own -----------------------------------------------------------------------

Trajectory NonlinearSys::simulate_random(
    const ReachProblem<sets::Set> &problem,
    const alg::AlgorithmOf<Trajectory, NonlinearSys, SimulationProblem> &alg, int64_t num_samples,
    Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, num_samples, m_, alg);
    }

    // 1. the simulation from random points of the sets
    const SimulationProblem sampled = aux_sampled_problem(problem, num_samples, m_, rng);
    // 2. the trajectories, computed by the algorithm of the user
    return simulate(sampled, alg);
}

Trajectory NonlinearSys::simulate_random(
    const ReachProblem<sets::Set> &problem,
    const alg::AlgorithmOf<Trajectory, NonlinearSys, SimulationProblem> &alg,
    int64_t num_samples) const {
    // 1. the trajectories of a fresh generator
    return aux_seeded(*this, problem, alg, num_samples);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
