// simulate_random - the exact trajectories of x' = A x + B u + c + E w from random points of a set
//
// With alg::Exact, num_samples points are drawn from the initial set; if the problem has an input
// set, as many inputs are drawn from it and held constant along the trajectories, and simulate
// computes the trajectories from them. Without an input set there is no input. The
// disturbance is drawn from its set as the input is. alg::RandomStandard,
// RandomGaussian and RandomRrt sample otherwise (extreme points and piecewise-constant inputs,
// normal draws, a random tree in the reachable set); they run the pieces with alg::Exact. The
// problem is the one reach takes, so one problem serves both; fields that a simulation does not use
// are refused. Raises Error::wrong_value if there is no initial set or num_samples < 1,
// Error::not_supported for a field the problem sets that is not used, and the errors of simulate.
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
//             disturbance_set - the zonotope of the disturbances, of dimension r (needs E), or none
//             t_final - the time horizon, positive and finite
//           alg - alg::Exact with its time_step, the sampling step; default: 0, which is every
//             max_step (dense output, smooth in a plot); or alg::RandomStandard,
//             alg::RandomGaussian, alg::RandomRrt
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
// See also: simulate, ContSet::rand_point, random_standard.h, random_gaussian.h, random_rrt.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/simulateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/algorithms/random_falsify.h"
#include "cora/dynamics/dynamics/algorithms/random_gaussian.h"
#include "cora/dynamics/dynamics/algorithms/random_rrt.h"
#include "cora/dynamics/dynamics/algorithms/random_standard.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/exact.h"
#include "cora/dynamics/linear_sys/algorithms/linear_simulate.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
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
#include "dynamics/linear_sys/private/priv_canonical_problem.h"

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
Trajectory aux_seeded(const LinearSys &sys, const ReachProblem<sets::Set> &problem, const Alg &alg,
                      int64_t num_samples) {
    Rng rng(kSeed);
    return sys.simulate_random(problem, alg, num_samples, rng);
}

/// The simulation with the default algorithm, dense.
Trajectory aux_default_algorithm(const LinearSys &sys, const ReachProblem<sets::Set> &problem,
                                 int64_t num_samples, Rng &rng) {
    return sys.simulate_random(problem, alg::LinearSimulateRandom{alg::Exact{}}, num_samples, rng);
}

/// The simulation with the default algorithm and the draws of a fresh generator.
Trajectory aux_default_seeded(const LinearSys &sys, const ReachProblem<sets::Set> &problem,
                              int64_t num_samples) {
    Rng rng(kSeed);
    return aux_default_algorithm(sys, problem, num_samples, rng);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::simulate_random are wrong.
void aux_check_inputs(const LinearSys &sys, const ReachProblem<sets::Set> &problem,
                      int64_t num_samples) {
    if (!(problem.initial_set.has_value())) {
        CORA_FAIL(Error::wrong_value, std::string("the problem needs an initial_set"));
    }
    if (!(num_samples >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "needs at least one sample, got " + std::to_string(num_samples));
    }
    // the trajectories are those of the states, which the noise does not reach: it is refused
    reject_unused(problem, Uses::disturbance_set);
    priv_check_uncertain_sets(sys, problem.disturbance_set, std::nullopt);
}

/// Raises if the inputs of LinearSys::simulate_random with an algorithm of one's own are wrong.
void aux_check_inputs(const LinearSys &sys, const ReachProblem<sets::Set> &problem,
                      int64_t num_samples,
                      const alg::AlgorithmOf<Trajectory, LinearSys, SimulationProblem> &alg) {
    aux_check_inputs(sys, problem, num_samples);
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


// The samplings -----------------------------------------------------------------------------------

/// The runs of one piece: alg::Exact sampled every time_step from x0 with the constant inputs u.
priv::SimulatePiece aux_piece(const LinearSys &sys, double time_step) {
    return [&sys, time_step](const Tensor &x0, const std::optional<Tensor> &u, double duration) {
        return sys.simulate({.initial_state = x0, .input = u, .t_final = duration},
                            alg::LinearSimulate{alg::Exact{.time_step = time_step}});
    };
}

/// The reachable set of the rrt sampling: alg::Standard with the step.
priv::ReachWithStep aux_reach(const LinearSys &sys) {
    return [&sys](const ReachProblem<> &p, double step) {
        return sys.reach(p, alg::Standard{.time_step = step});
    };
}

/// The runs of one algorithm of simulate_random from the draws of rng.
Trajectory aux_run(const LinearSys &sys, const ReachProblem<sets::Set> &problem,
                   const alg::Exact &alg, int64_t num_samples, Rng &rng) {
    const SimulationProblem sampled = aux_sampled_problem(problem, num_samples, rng);
    return sys.simulate(sampled, alg::LinearSimulate{alg});
}
// the samplings take their runs piece by piece
Trajectory aux_run(const LinearSys &sys, const ReachProblem<sets::Set> &problem,
                   const alg::RandomStandard &alg, int64_t num_samples, Rng &rng) {
    return priv::priv_random_standard(problem, alg, num_samples, rng,
                                      aux_piece(sys, alg.time_step));
}
Trajectory aux_run(const LinearSys &sys, const ReachProblem<sets::Set> &problem,
                   const alg::RandomGaussian &alg, int64_t num_samples, Rng &rng) {
    return priv::priv_random_gaussian(problem, alg, num_samples, rng,
                                      aux_piece(sys, alg.time_step));
}
// a random tree over the reachable set
Trajectory aux_run(const LinearSys &sys, const ReachProblem<sets::Set> &problem,
                   const alg::RandomRrt &alg, int64_t num_samples, Rng &rng) {
    return priv::priv_random_rrt(problem, alg, num_samples, rng, aux_piece(sys, alg.reach_step),
                                 aux_reach(sys));
}
Trajectory aux_run(const LinearSys &sys, const ReachProblem<sets::Set> &problem,
                   const alg::RandomFalsify &alg, int64_t num_samples, Rng &rng) {
    const double step =
        alg.time_step > 0 ? alg.time_step : problem.t_final / (10.0 * double(alg.nr_const_inp));
    const priv::Falsifier falsifier = [&](const FalsifyProblem &search,
                                          const specification::Specification &spec) {
        return falsify(sys, search, {spec}, {.n_const_inp = alg.nr_const_inp}).run;
    };
    return priv::priv_random_falsify(problem, alg, num_samples, rng, sys.output_dim(), falsifier,
                                     aux_piece(sys, step));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory LinearSys::simulate_random(const ReachProblem<sets::Set> &problem,
                                      const alg::LinearSimulateRandom &alg, int64_t num_samples,
                                      Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, num_samples);
        validate_options(alg);
    }

    // 1. the disturbance and the offset as inputs, which the samplings draw together
    const auto canonical = priv_canonical_problem(*this, problem);
    const LinearSys &sys = canonical ? canonical->sys : *this;
    const ReachProblem<sets::Set> &drawn = canonical ? canonical->problem : problem;
    // 2. the trajectories of the algorithm: exact from uniform draws, or a sampling
    return std::visit([&](const auto &a) { return aux_run(sys, drawn, a, num_samples, rng); }, alg);
}

Trajectory LinearSys::simulate_random(const ReachProblem<sets::Set> &problem,
                                      const alg::LinearSimulateRandom &alg,
                                      int64_t num_samples) const {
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
        aux_check_inputs(*this, problem, num_samples, alg);
    }

    // 1. the disturbance and the offset as inputs
    const auto canonical = priv_canonical_problem(*this, problem);
    // 2. the simulation from random points of the sets
    const SimulationProblem sampled =
        aux_sampled_problem(canonical ? canonical->problem : problem, num_samples, rng);
    // 3. the trajectories, computed by the algorithm of the user
    return (canonical ? canonical->sys : *this).simulate(sampled, alg);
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
