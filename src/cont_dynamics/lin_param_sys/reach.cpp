// reach - the reachable sets of x' = A x + B u + c with A in a matrix zonotope, for every u(t) in U
//
// The center of the input set becomes the constant input u_trans and the set loses it; without an
// input set both are the origin. init_reach computes the first step and post every further one; the
// steps cover [0, t_final] in floor(t_final / time_step) steps (up to the step-count tolerance).
// Sets that explode are not detected. Raises Error::wrong_value if there is no initial set, t_final
// is not finite or below one time_step, or an option is invalid; Error::dimension_mismatch if the
// input set does not fit the m columns of B; Error::not_supported if the problem sets a field that
// this system does not use.
//
// Syntax:
//           ReachSet<> R = sys.reach(problem, alg);
//
// Inputs:
//           sys - a linear parametric system
//           problem - the reach problem:
//             initial_set - the set X0, a zonotope of dimension n (required)
//             input_set - the set U of u(t), a zonotope of dimension m (needs B), or none
//             t_final - the time horizon, finite and at least one time_step
//           alg - alg::LinParamStandard with time_step (required), taylor_terms, zonotope_order,
//             intermediate_terms and comp_time_point
//
// Outputs:
//           R.time_interval - the set of each step over [k dt, (k+1) dt]
//           R.time_point - with comp_time_point, X0 and the set at the end of each step; else empty
//           R.time_step - the step size dt
//
// See also: init_reach, post, LinearSys::reach

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/lin_param_sys/private/priv.h"
#include "cora/cont_dynamics/algorithms/algorithm.h"
#include "cora/cont_dynamics/algorithms/lin_param_reach.h"
#include "cora/cont_dynamics/algorithms/lin_param_standard.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the problem of LinParamSys::reach is wrong.
void aux_check_problem(const LinParamSys &self, const ReachProblem<> &problem) {
    // the fields the system uses
    reject_unused("reach", problem, Uses::nothing);
    // an initial set, a finite positive horizon, an input set of B's columns
    if (!(problem.initial_set.has_value())) {
        CORA_FAIL(Error::wrong_value, std::string("reach: the problem needs an initial_set"));
    }
    if (!(std::isfinite(problem.t_final) && problem.t_final >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "reach: t_final must be finite and at least one time_step, got " +
                      std::to_string(problem.t_final));
    }
    if (!(!problem.input_set || (self.B() && problem.input_set->dim() == self.input_dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "reach: the input set needs B and its " + std::to_string(self.input_dim()) +
                      " columns, got the dimension " + std::to_string(problem.input_set->dim()));
    }
}

/// Raises if the inputs of LinParamSys::reach are wrong.
void aux_check_inputs(const LinParamSys &self, const ReachProblem<> &problem,
                      const alg::ReachOf<LinParamSys> &alg) {
    validate_options(alg);
    aux_check_problem(self, problem);
    alg.check(self, problem);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> LinParamSys::reach(const ReachProblem<> &problem,
                              const alg::ReachOf<LinParamSys> &alg) const {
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
