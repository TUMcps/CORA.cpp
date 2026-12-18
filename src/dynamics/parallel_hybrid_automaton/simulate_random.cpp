// simulate_random - runs of a parallel hybrid automaton from random points of the initial set
//
// num_samples points drawn uniformly from the initial set, each run with one constant input drawn
// from the set of the global inputs, simulated from the start tuple (simulate). CORA also draws
// vertices and boundary points by fractions; the points here are those of rand_point.
//
// Raises Error::wrong_value if the problem has no zonotope initial set, num_samples < 1 or
// time_step <= 0; as simulate does.
//
// Syntax:
//           traj = PHA.simulate_random(problem, num_samples, rng);
//           traj = PHA.simulate_random(problem, num_samples, rng, time_step);
//
// Inputs:
//           PHA - a parallel hybrid automaton
//           problem - the problem of reach: initial_set, start_locations, t_start, t_final,
//             input_set
//           num_samples - the number of runs
//           rng - the random number generator
//           time_step - the step of the points of the runs; optional, default: 0.01
//
// Outputs:
//           traj - the runs (num_samples, 1, K + 1, N) with the location index of every point
//
// See also: ParallelHybridAutomaton::simulate, reach

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@parallelHybridAutomaton/simulateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "dynamics/hybrid_automaton/private/priv.h"
#include "dynamics/parallel_hybrid_automaton/private/priv.h"

#include <cstdint>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ParallelHybridAutomaton::simulate_random are wrong.
void aux_check_inputs(const ParallelHybridAutomaton &PHA, const ParallelReachProblem &problem,
                      int64_t num_samples, double time_step) {
    if (!(problem.initial_set && num_samples >= 1 && time_step > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("simulate_random needs an initial_set, "
                                                  "num_samples >= 1 and time_step > 0"));
    }
    priv_check_tuple(PHA, problem.start_locations);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory ParallelHybridAutomaton::simulate_random(const ParallelReachProblem &problem,
                                                    int64_t num_samples, Rng &rng,
                                                    double time_step) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, num_samples, time_step);
    }

    // 1. the random start states and inputs
    const HybridSimulationProblem p =
        priv_random_problem(*problem.initial_set, problem.input_set, num_samples, rng,
                            problem.t_start, problem.t_final, time_step);
    // 2. the runs from the start tuple
    return simulate({.initial_state = p.initial_state,
                     .start_locations = problem.start_locations,
                     .t_start = p.t_start,
                     .t_final = p.t_final,
                     .input = p.input,
                     .time_step = time_step});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
