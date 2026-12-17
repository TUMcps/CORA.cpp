// simulate - runs of a parallel hybrid automaton
//
// The runs of HybridAutomaton::simulate on the location products (built when a run first reaches
// them): each run flows in the product of its tuple and jumps where it leaves the merged invariant
// through a merged guard. The location of every point is a location index (location_tuple gives
// the tuple), -1 after a run stops.
//
// Raises Error::wrong_value if the start locations are no tuple, time_step <= 0 or
// t_final <= t_start; Error::dimension_mismatch if the initial state has not N entries or the
// input not the G global inputs and one row per step.
//
// Syntax:
//           traj = PHA.simulate(problem);
//
// Inputs:
//           PHA - a parallel hybrid automaton with N joint states and G global inputs
//           problem - initial_state (N) or (M, N), start_locations, t_start, t_final, the global
//             input (G), (K, G) or (M, K, G), time_step
//
// Outputs:
//           traj - the runs (M, 1, K + 1, N) with the location index of every point
//
// See also: HybridAutomaton::simulate, simulate_random, reach

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Charlent, Johann Schoepfer, Niklas Kochdumper
// CORA: hybridDynamics/@parallelHybridAutomaton/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/hybrid_automaton/private/priv.h"
#include "dynamics/parallel_hybrid_automaton/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ParallelHybridAutomaton::simulate are wrong.
void aux_check_inputs(const ParallelHybridAutomaton &PHA, const ParallelSimulationProblem &p) {
    const Tensor &x0 = p.initial_state;
    if (!(x0.defined() && (x0.ndim() == 1 || x0.ndim() == 2) && x0.shape().back() == PHA.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "initial_state must be (N) or (M, N), N = " + std::to_string(PHA.dim()));
    }
    if (!(p.time_step > 0 && p.t_final > p.t_start)) {
        CORA_FAIL(Error::wrong_value, std::string("need time_step > 0 and t_final > t_start"));
    }
    if (!(!p.input || p.input->shape().back() == PHA.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the input needs the " + std::to_string(PHA.input_dim()) + " global inputs");
    }
    priv_check_tuple(PHA, p.start_locations);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory ParallelHybridAutomaton::simulate(const ParallelSimulationProblem &problem) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem);
    }

    // 1. the start states, one row per run, all in the index of the start tuple
    const Tensor X0 = problem.initial_state.ndim() == 1 ? problem.initial_state.expand_dims(0)
                                                        : problem.initial_state;
    const std::vector<int64_t> starts(std::size_t(X0.shape()[0]),
                                      location_index(problem.start_locations));
    // 2. the problem of the runs
    const HybridSimulationProblem p{.initial_state = X0,
                                    .start_location = starts.front(),
                                    .t_start = problem.t_start,
                                    .t_final = problem.t_final,
                                    .input = problem.input,
                                    .time_step = problem.time_step};
    // 3. the runs on the products, built when a run first reaches them
    ProductCache cache;
    return priv_simulate_runs(priv_location_at(*this, cache), X0, starts, p);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
