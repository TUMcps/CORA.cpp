// simulate - trajectories of a nonlinear system at given or random parameters
//
// Every run follows x' = f(x, u, p) with constant parameters p, by NonlinearSys::simulate. simulate
// needs the parameters of the problem; simulate_random draws the start points, the inputs and one
// parameter vector per run. Such a run is one of a system with varying parameters as well.
//
// Syntax:
//           Trajectory T = sys.simulate(problem);
//           Trajectory T = sys.simulate_random(problem, num_samples);
//           Trajectory T = sys.simulate_random(problem, num_samples, rng);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and q parameters
//           problem - the simulation problem, or for simulate_random the problem of reach:
//             initial_state - the start points, rows (N, n)
//             input - the constant input: rows (N, m) or one vector (m), if the system has inputs
//             parameter - the parameters: one vector (q) or a row per run (N, q), required
//             t_final - the time horizon, positive
//           num_samples - the number of runs, at least 1
//           rng - the random number generator; default: a fresh Rng(kSeed)
//
// Outputs:
//           T - the trajectories, one per start point
//
// See also: at, NonlinearSys::simulate, reach

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@nonlinParamSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "dynamics/dynamics/private/priv_simulate_members.h"
#include "dynamics/nonlin_param_sys/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The runs with the draws of a fresh generator Rng(kSeed): the same at each call.
Trajectory aux_seeded(const NonlinParamSys &sys, const ReachProblem<sets::Set> &problem,
                      int64_t num_samples) {
    Rng rng(kSeed);
    return sys.simulate_random(problem, num_samples, rng);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinParamSys::simulate_random are wrong.
void aux_check_inputs(const NonlinParamSys &self, const ReachProblem<sets::Set> &problem,
                      int64_t num_samples) {
    priv_check_random(self, problem, Uses::parameter_set, num_samples);
    priv_check_parameter_set(problem.parameter_set, self.param_dim(), false);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory NonlinParamSys::simulate_impl(const SimulationProblem &problem) const {
    // 1. there are parameters
    if (!problem.parameter) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the problem needs the values of the parameters (parameter)"));
    }
    // 2. they fit the start points
    priv_check_parameter(problem, q_);
    // 3. the runs of the systems at the parameters
    return priv_simulate_members(problem, *problem.parameter,
                                 [this](const Tensor &p) { return at(p); });
}

Trajectory NonlinParamSys::simulate_random(const ReachProblem<sets::Set> &problem,
                                           int64_t num_samples, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, num_samples);
    }

    // 1. the parameters of every run
    const Tensor p = problem.parameter_set->rand_point(num_samples, rng);
    // 2. the runs from random points of the sets
    return priv_simulate_random_members(*this, problem, p, rng);
}

Trajectory NonlinParamSys::simulate_random(const ReachProblem<sets::Set> &problem,
                                           int64_t num_samples) const {
    // 1. the runs
    return aux_seeded(*this, problem, num_samples);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
