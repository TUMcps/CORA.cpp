// reach - the reachable sets of a nonlinear system for all parameters of an interval
//
// The sets hold every state that x' = f(x, u, p) reaches from the initial set for the inputs u(t)
// in the input set and the parameters in the parameter set, constant or varying as the type of the
// system says. "linearization" and "linearization_adaptive" are those of NonlinearSys on the system
// whose states or inputs include the parameters (nonlinear_sys), or at the parameters if they are
// numbers; "param_linearization" is a step of a linear system with a matrix set per step, and the
// only one that takes one parameter set per step.
//
// Syntax:
//           ReachSet<> R = sys.reach(problem, alg);
//           ReachSet<> R = sys.reach(problem, name);
//           ReachSet<> R = sys.reach(problem, name, options);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and q parameters
//           problem - the reach problem:
//             initial_set - the set X0, a zonotope of dimension n (required)
//             input_set - the set U of u(t), a zonotope of dimension m; none: the input 0
//             parameter_set - the parameters, an interval (q), or one per step (K, q) (required)
//             t_final - the time horizon, finite and positive
//           alg - alg::Linearization, alg::LinearizationAdaptive or alg::ParamLinearization
//           name - the name of the algorithm
//           options - its options by name; optional, default: those of the algorithm
//
// Outputs:
//           R.time_interval - the set over each step
//           R.time_point - X0 and the set at the end of each step
//           R.time_step - the step size; 0 with the times in R.time for an adaptive one
//
// Guarantee: outer
//
// See also: init_reach, post, output_set, simulate_random
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008, pp. 4042-4048.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/reach.m
// CORALean: ContDynamics/NonlinParamSys/Operations/ReachFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "dynamics/nonlin_param_sys/private/priv.h"

#include <cmath>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinParamSys::reach are wrong.
void aux_check_inputs(const NonlinParamSys &self, const ReachProblem<> &problem,
                      const alg::ReachOf<NonlinParamSys> &alg) {
    validate_options(alg, problem);
    reject_unused(problem, Uses::parameter_set);
    // the sets and the horizon; the algorithm says whether it takes parameters per step
    priv_check_parameter_set(problem.parameter_set, self.param_dim(), true);
    if (!problem.initial_set || problem.initial_set->dim() != self.dim() ||
        (problem.input_set && problem.input_set->dim() != self.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch, "needs an initial_set of the " +
                                                 std::to_string(self.dim()) +
                                                 " states and, if any, an input_set of the " +
                                                 std::to_string(self.input_dim()) + " inputs");
    }
    if (!(std::isfinite(problem.t_final) && problem.t_final > 0)) {
        CORA_FAIL(Error::wrong_value,
                  "t_final must be finite and positive, got " + std::to_string(problem.t_final));
    }
    alg.check(self, problem);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> NonlinParamSys::reach(const ReachProblem<> &problem,
                                 const alg::ReachOf<NonlinParamSys> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the reachable sets, computed by the algorithm
    return alg.run(*this, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
