// simulate - runs of a hybrid automaton
//
// Every run flows in its location (exactly for a linear flow) and is recorded at the multiples of
// time_step. When a step leaves the invariant, bisection finds the time the run leaves it; the
// first transition whose guard holds that point fires: the reset maps it, the run continues in the
// target for the rest of the step. A run that leaves its invariant where no guard holds it stops;
// its later points are NaN and their location -1. At most 20 jumps fit into one step.
//
// Raises Error::dimension_mismatch if initial_state has another shape, the number of start
// locations is not the number of runs, or the input has fewer rows than steps; Error::wrong_value
// if time_step is not positive, t_final is not after t_start, or a start location does not exist.
//
// Syntax:
//           traj = HA.simulate(problem);
//
// Inputs:
//           HA - a hybrid automaton with n states
//           problem - the problem: initial_state is the start state (n) or one per run (M, n);
//             start_location the location of the runs, or start_locations one per run; t_start and
//             t_final the time horizon, t_final > t_start; input the input, constant (m), or one
//             per step (K, m) or per run and step (M, K, m); time_step the sampling time of the
//             runs, default 0.01
//
// Outputs:
//           traj - the runs as a Trajectory with the states (M, 1, K + 1, n), the inputs and the
//             location of every point
//
// See also: reach, identify

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   17-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: hybridDynamics/@hybridAutomaton/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/hybrid_automaton/private/priv.h"

#include "cora/global/error.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// The number of steps of the simulation.
int64_t aux_steps(const HybridSimulationProblem &problem) {
    return int64_t(
        std::ceil((problem.t_final - problem.t_start) / problem.time_step - numerics::kStepCount));
}

/// The start location of every run: the given ones, or the same one for all.
std::vector<int64_t> aux_starts(const HybridSimulationProblem &problem, int64_t M) {
    std::vector<int64_t> starts = problem.start_locations;
    if (starts.empty()) {
        starts.assign(std::size_t(M), problem.start_location);
    }
    return starts;
}

/// Raises if the inputs of HybridAutomaton::simulate are wrong.
void aux_check_inputs(const Tensor &x0, int64_t n, const HybridSimulationProblem &problem,
                      int64_t L) {
    if (!(x0.defined() && (x0.ndim() == 1 || x0.ndim() == 2) && x0.shape().back() == n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "initial_state must be (n) or (M, n), n = " + std::to_string(n));
    }
    if (!(problem.time_step > 0 && problem.t_final > problem.t_start)) {
        CORA_FAIL(Error::wrong_value, std::string("need time_step > 0 and t_final > t_start"));
    }
    // one start location per run, each a location of the automaton
    const int64_t M = x0.ndim() == 1 ? 1 : x0.shape()[0];
    const std::vector<int64_t> starts = aux_starts(problem, M);
    if (!(int64_t(starts.size()) == M)) {
        CORA_FAIL(Error::dimension_mismatch, std::string("one start location per run"));
    }
    for (const int64_t s : starts) {
        if (!(s >= 0 && s < L)) {
            CORA_FAIL(Error::wrong_value, "no location " + std::to_string(s));
        }
    }
    // the input needs one row per step
    const auto &u = problem.input;
    if (!(!u || u->ndim() == 1 || u->shape()[u->ndim() - 2] >= aux_steps(problem))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the input needs one row per step (" + std::to_string(aux_steps(problem)) + ")");
    }
}


} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory HybridAutomaton::simulate(const HybridSimulationProblem &problem) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem.initial_state, dim(), problem, int64_t(locations_.size()));
    }

    // 1. the start states, one row per run
    const Tensor X0 = problem.initial_state.ndim() == 1 ? problem.initial_state.expand_dims(0)
                                                        : problem.initial_state;
    // 2. the number of runs
    const int64_t M = X0.shape()[0];
    // 3. the start location of each run
    const std::vector<int64_t> starts = aux_starts(problem, M);
    // 4. the runs one after the other, each step by step, with the location of every point
    return priv_simulate_runs(
        [this](int64_t i) -> const Location & { return locations_[std::size_t(i)]; }, X0, starts,
        problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
