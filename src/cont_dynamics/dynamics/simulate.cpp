// simulate - the trajectories of a system from start points, by the default algorithm of its class
//
// The entry point of every system: a SimulationProblem gives a Trajectory, the same call for a
// linear, a nonlinear, a discrete-time system and a network controlled one. Each class checks the
// problem in its `simulate_impl` against its own state and input dimensions, and runs the default
// algorithm; the entry points of a class that take the algorithm and further options stay. Raises
// Error::wrong_value if input and input_signal are both given or the signal is empty.
//
// Syntax:
//           Trajectory T = sys.simulate(problem);
//
// Inputs:
//           sys - any system
//           problem - the simulation problem:
//             initial_state - the start points (N, n), required
//             input - a constant input per start point (N, m) or one input (m); default: none
//             input_signal - the input of each step of a discrete-time system; default: none
//             t_final - the time horizon, positive
//             with_output - whether a discrete-time system also gives the outputs; default: false
//
// Outputs:
//           T - the trajectories, one per start point, with the states at the sample times
//
// See also: LinearSys::simulate, NonlinearSys::simulate, NonlinearSysDT::simulate

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's systems each have their own simulate; this is the entry of the base class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/dynamics.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Dynamics::simulate are wrong.
void aux_check_inputs(const SimulationProblem &problem) {
    if (problem.input && problem.input_signal) {
        CORA_FAIL(Error::wrong_value,
                  std::string("simulate: give input or input_signal, not both"));
    }
    if (problem.input_signal && problem.input_signal->empty()) {
        CORA_FAIL(Error::wrong_value, std::string("simulate: input_signal has no step"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory Dynamics::simulate(const SimulationProblem &problem) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem);
    }

    // 1. the class's simulation, which checks the problem
    return simulate_impl(problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
