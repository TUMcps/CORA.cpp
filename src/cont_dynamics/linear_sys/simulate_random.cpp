// simulate_random - the exact trajectories of x' = A x + B u from random points of a set
//
// num_samples points are drawn from the initial set; if the problem has an input set, as many
// inputs are drawn from it and held constant along the trajectories. Then simulate computes the
// trajectories from them. Without an input set there is no input. The problem is the one reach
// takes, so one problem serves both; fields that a simulation does not use are refused. Raises
// Error::wrong_value if there is no initial set or num_samples < 1, Error::not_supported for a
// field the problem sets that is not used, and the errors of simulate.
//
// Syntax:
//           Trajectory T = sys.simulate_random(problem, alg, num_samples, rng);
//           Trajectory T = sys.simulate_random(problem, alg, num_samples);
//           Trajectory T = sys.simulate_random(problem, num_samples, rng);
//           Trajectory T = sys.simulate_random(problem, num_samples);
//           Trajectory T = sys.simulate_random(problem, custom, num_samples, rng);
//           Trajectory T = sys.simulate_random(problem, custom, num_samples);
//           Trajectory T = sys.simulate_random(problem, name, num_samples, rng);
//           Trajectory T = sys.simulate_random(problem, name, num_samples, rng, options);
//
// Inputs:
//           sys - a linear system
//           problem - the problem of reach:
//             initial_set - the set the start points are drawn from, any set of dimension n
//               (required)
//             input_set - the zonotope the constant inputs are drawn from, of dimension m (needs
//               B), or none
//             t_final - the time horizon, positive and finite
//           alg - alg::Exact with its time_step, the sampling step, positive; default: 0, which is
//             t_final / 100, so 100 samples over the horizon
//           num_samples - the number of trajectories, at least 1
//           rng - the random generator, whose stream the draws continue, optional (default: a
//             fresh Rng(kSeed)), so a call without one gives the same trajectories each time
//           name - the name of a registered algorithm (cora::choices), with its options by name
//           options - the options of the algorithm of that name, optional
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           T - the num_samples trajectories, as returned by simulate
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
#include "cora/cont_dynamics/algorithms/exact.h"
#include "cora/cont_dynamics/algorithms/linear_simulate.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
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
Trajectory aux_seeded(const LinearSys &sys, const ReachProblem<sets::Set> &problem, const Alg &alg,
                      int64_t num_samples) {
    Rng rng(kSeed);
    return sys.simulate_random(problem, alg, num_samples, rng);
}

/// The simulation with the default algorithm, sampled every t_final / 100.
Trajectory aux_default_algorithm(const LinearSys &sys, const ReachProblem<sets::Set> &problem,
                                 int64_t num_samples, Rng &rng) {
    return sys.simulate_random(problem, alg::LinearSimulate{alg::Exact{}}, num_samples, rng);
}

/// The simulation with the default algorithm and the draws of a fresh generator.
Trajectory aux_default_seeded(const LinearSys &sys, const ReachProblem<sets::Set> &problem,
                              int64_t num_samples) {
    Rng rng(kSeed);
    return aux_default_algorithm(sys, problem, num_samples, rng);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::simulate_random are wrong.
void aux_check_inputs(const ReachProblem<sets::Set> &problem, int64_t num_samples) {
    if (!(problem.initial_set.has_value())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("simulate_random: the problem needs an initial_set"));
    }
    if (!(num_samples >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "simulate_random: needs at least one sample, got " + std::to_string(num_samples));
    }
    // a field that a simulation does not use would be ignored without a word
    reject_unused("simulate_random", problem, Uses::nothing);
}

/// Raises if the inputs of LinearSys::simulate_random with an algorithm of one's own are wrong.
void aux_check_inputs(const ReachProblem<sets::Set> &problem, int64_t num_samples,
                      const alg::AlgorithmOf<Trajectory, LinearSys, SimulationProblem> &alg) {
    aux_check_inputs(problem, num_samples);
    validate_options(alg);
}

/// The simulation problem from `num_samples` random points of the initial set, with as many random
/// inputs of the input set if there is one.
SimulationProblem aux_sampled_problem(const ReachProblem<sets::Set> &problem, int64_t num_samples,
                                      Rng &rng) {
    const Tensor x0 = (*problem.initial_set)->rand_point(num_samples, rng);
    std::optional<Tensor> u;
    if (problem.input_set) {
        u = problem.input_set->rand_point(num_samples, rng);
    }
    return {.initial_state = x0, .input = u, .t_final = problem.t_final};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory LinearSys::simulate_random(const ReachProblem<sets::Set> &problem,
                                      const alg::LinearSimulate &alg, int64_t num_samples,
                                      Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, num_samples);
    }

    // 1. the simulation from random points of the sets
    const SimulationProblem sampled = aux_sampled_problem(problem, num_samples, rng);
    // 2. the trajectories, sampled every t_final / 100 unless the algorithm says otherwise
    return simulate(sampled, with_default_time_step(alg, problem.t_final));
}

Trajectory LinearSys::simulate_random(const ReachProblem<sets::Set> &problem,
                                      const alg::LinearSimulate &alg, int64_t num_samples) const {
    // 1. the trajectories of a fresh generator
    return aux_seeded(*this, problem, alg, num_samples);
}

Trajectory LinearSys::simulate_random(const ReachProblem<sets::Set> &problem, int64_t num_samples,
                                      Rng &rng) const {
    // 1. the trajectories of the default algorithm
    return aux_default_algorithm(*this, problem, num_samples, rng);
}

Trajectory LinearSys::simulate_random(const ReachProblem<sets::Set> &problem,
                                      int64_t num_samples) const {
    // 1. the trajectories of the default algorithm and a fresh generator
    return aux_default_seeded(*this, problem, num_samples);
}


// An algorithm of one's own -----------------------------------------------------------------------

Trajectory
LinearSys::simulate_random(const ReachProblem<sets::Set> &problem,
                           const alg::AlgorithmOf<Trajectory, LinearSys, SimulationProblem> &alg,
                           int64_t num_samples, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, num_samples, alg);
    }

    // 1. the simulation from random points of the sets
    const SimulationProblem sampled = aux_sampled_problem(problem, num_samples, rng);
    // 2. the trajectories, computed by the algorithm of the user
    return simulate(sampled, alg);
}

Trajectory
LinearSys::simulate_random(const ReachProblem<sets::Set> &problem,
                           const alg::AlgorithmOf<Trajectory, LinearSys, SimulationProblem> &alg,
                           int64_t num_samples) const {
    // 1. the trajectories of a fresh generator
    return aux_seeded(*this, problem, alg, num_samples);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
