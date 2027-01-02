// simulate_random - trajectories of a nonlinear system from random start points
//
// Draws `num_samples` random start points from the initial set and, for a system with inputs, one
// random constant input per trajectory from the input set, and simulates them as simulate does
// (alg::RungeKutta4). alg::RandomStandard, RandomGaussian and RandomRrt sample otherwise (extreme
// points and piecewise-constant inputs, normal draws, a random tree in the reachable set); they run
// the pieces with alg::RungeKutta4. The problem is the one reach takes, so one problem serves both;
// fields that a simulation does not use are refused.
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
//           alg - alg::RungeKutta4, as for simulate; time_step left at 0 gives every integration
//             step (dense output, smooth in a plot); or alg::RandomStandard,
//             alg::RandomGaussian, alg::RandomRrt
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
// See also: simulate, ContSet::rand_point, random_standard.h, random_gaussian.h, random_rrt.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/simulateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/algorithms/nonlinear_simulate.h"
#include "cora/dynamics/dynamics/algorithms/random_falsify.h"
#include "cora/dynamics/dynamics/algorithms/random_gaussian.h"
#include "cora/dynamics/dynamics/algorithms/random_rrt.h"
#include "cora/dynamics/dynamics/algorithms/random_standard.h"
#include "cora/dynamics/dynamics/algorithms/runge_kutta4.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/falsify.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "cora/specification/specification.h"
#include "dynamics/dynamics/private/priv_simulate_random.h"

#include <cstdint>
#include <optional>
#include <string>
#include <variant>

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

/// The simulation with the default algorithm, dense.
Trajectory aux_default_algorithm(const NonlinearSys &sys, const ReachProblem<sets::Set> &problem,
                                 int64_t num_samples, Rng &rng) {
    return sys.simulate_random(problem, alg::NonlinearSimulateRandom{alg::RungeKutta4{}},
                               num_samples, rng);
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
        CORA_FAIL(Error::wrong_value, std::string("the problem needs an initial_set"));
    }
    if (!(num_samples >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "needs at least one sample, got " + std::to_string(num_samples));
    }
    if (!(m > 0 || !problem.input_set)) {
        CORA_FAIL(Error::not_supported,
                  std::string("the system has no inputs; leave input_set empty"));
    }
    if (!(m == 0 || (problem.input_set && problem.input_set->dim() == m))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the input_set must be a set of the " + std::to_string(m) + " inputs");
    }
    // a field that a simulation does not use would be ignored without a word
    reject_unused(problem, Uses::nothing);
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


// The samplings -----------------------------------------------------------------------------------

/// The runs of one piece: alg::RungeKutta4 sampled every time_step from x0 with the inputs u.
priv::SimulatePiece aux_piece(const NonlinearSys &sys, double time_step) {
    return [&sys, time_step](const Tensor &x0, const std::optional<Tensor> &u, double duration) {
        return sys.simulate({.initial_state = x0, .input = u, .t_final = duration},
                            alg::NonlinearSimulate{alg::RungeKutta4{.time_step = time_step}});
    };
}

/// The reachable set of the rrt sampling: alg::Linearization with the step.
priv::ReachWithStep aux_reach(const NonlinearSys &sys) {
    return [&sys](const ReachProblem<> &p, double step) {
        return sys.reach(p, alg::Linearization{.time_step = step});
    };
}

/// The runs of one algorithm of simulate_random from the draws of rng.
Trajectory aux_run(const NonlinearSys &sys, const ReachProblem<sets::Set> &problem,
                   const alg::RungeKutta4 &alg, int64_t num_samples, int64_t m, Rng &rng) {
    const SimulationProblem sampled = aux_sampled_problem(problem, num_samples, m, rng);
    return sys.simulate(sampled, alg::NonlinearSimulate{alg});
}
Trajectory aux_run(const NonlinearSys &sys, const ReachProblem<sets::Set> &problem,
                   const alg::RandomStandard &alg, int64_t num_samples, int64_t /*m*/, Rng &rng) {
    return priv::priv_random_standard(problem, alg, num_samples, rng,
                                      aux_piece(sys, alg.time_step));
}
Trajectory aux_run(const NonlinearSys &sys, const ReachProblem<sets::Set> &problem,
                   const alg::RandomGaussian &alg, int64_t num_samples, int64_t /*m*/, Rng &rng) {
    return priv::priv_random_gaussian(problem, alg, num_samples, rng,
                                      aux_piece(sys, alg.time_step));
}
Trajectory aux_run(const NonlinearSys &sys, const ReachProblem<sets::Set> &problem,
                   const alg::RandomRrt &alg, int64_t num_samples, int64_t /*m*/, Rng &rng) {
    return priv::priv_random_rrt(problem, alg, num_samples, rng, aux_piece(sys, alg.reach_step),
                                 aux_reach(sys));
}
Trajectory aux_run(const NonlinearSys &sys, const ReachProblem<sets::Set> &problem,
                   const alg::RandomFalsify &alg, int64_t num_samples, int64_t /*m*/, Rng &rng) {
    const double step =
        alg.time_step > 0 ? alg.time_step : problem.t_final / (10.0 * double(alg.nr_const_inp));
    const priv::Falsifier falsifier = [&](const FalsifyProblem &search,
                                          const specification::Specification &spec) {
        return falsify(sys, search, {spec}, {.n_const_inp = alg.nr_const_inp, .time_step = step})
            .run;
    };
    return priv::priv_random_falsify(problem, alg, num_samples, rng, sys.output_dim(), falsifier,
                                     aux_piece(sys, step));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory NonlinearSys::simulate_random(const ReachProblem<sets::Set> &problem,
                                         const alg::NonlinearSimulateRandom &alg,
                                         int64_t num_samples, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, num_samples, m_);
        validate_options(alg);
    }

    // 1. the trajectories of the algorithm: Runge-Kutta from uniform draws, or a sampling
    return std::visit(
        [&](const auto &a) { return aux_run(*this, problem, a, num_samples, m_, rng); }, alg);
}

Trajectory NonlinearSys::simulate_random(const ReachProblem<sets::Set> &problem,
                                         const alg::NonlinearSimulateRandom &alg,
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
