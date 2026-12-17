// simulate_random - runs of a hybrid automaton from random points of the initial set
//
// num_samples points drawn uniformly from the initial set, each run with one constant input drawn
// from the input set, simulated from the start location from t_start to t_final (simulate). CORA
// also draws vertices and boundary points by fractions; the points here are those of rand_point.
//
// Raises Error::wrong_value if the problem has no zonotope initial set, more than one input set,
// num_samples < 1 or time_step <= 0; as simulate does.
//
// Syntax:
//           traj = HA.simulate_random(problem, num_samples, rng);
//           traj = HA.simulate_random(problem, num_samples, rng, time_step);
//
// Inputs:
//           HA - a hybrid automaton
//           problem - the problem of reach: initial_set, start_location, t_start, t_final, at most
//             one input set
//           num_samples - the number of runs
//           rng - the random number generator
//           time_step - the step of the points of the runs; optional, default: 0.01
//
// Outputs:
//           traj - the runs (num_samples, 1, K + 1, n) with the location of every point
//
// See also: HybridAutomaton::simulate, HybridAutomaton::reach

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@hybridAutomaton/simulateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of HybridAutomaton::simulate_random are wrong.
void aux_check_inputs(const HybridReachProblem &p, int64_t num_samples, double time_step) {
    if (!(p.initial_set && p.input_set.size() <= 1 && num_samples >= 1 && time_step > 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("simulate_random needs an initial_set, at most one input set, "
                              "num_samples >= 1 and time_step > 0"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory HybridAutomaton::simulate_random(const HybridReachProblem &problem, int64_t num_samples,
                                            Rng &rng, double time_step) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, num_samples, time_step);
    }

    // 1. the input set, if any
    const std::optional<sets::Zonotope> U =
        problem.input_set.empty() ? std::nullopt : std::optional(problem.input_set.front());
    // 2. the random start states and inputs
    HybridSimulationProblem p = priv_random_problem(*problem.initial_set, U, num_samples, rng,
                                                    problem.t_start, problem.t_final, time_step);
    p.start_location = problem.start_location;
    // 3. the runs
    return simulate(p);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
