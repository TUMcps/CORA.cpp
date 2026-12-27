// error_solution - what a set of time-varying inputs adds within one step
//
//           {int_0^r e^{A (r - s)} v(s) ds | A in the set, v(s) in V}
//
// The series of the integral, order by order times V, plus the remainder times the interval hull of
// V. It holds the solution at the end of the step and, where V holds the origin, at every time of
// the step. Reachability of a nonlinear system adds its linearization error V this way.
//
// Syntax:
//           Zonotope S = sys.error_solution(V, alg);
//
// Inputs:
//           sys - a linear parametric system of dimension n
//           V - the set of the inputs in the state space, a zonotope of dimension n
//           alg - alg::LinParamStandard, the options of init_reach
//
// Outputs:
//           S - the input solution, a zonotope of dimension n
//
// Guarantee: outer
//
// See also: init_reach, init_reach_input_dependence

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/errorSolution.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/algorithms/lin_param_reach.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv.h"

#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinParamSys::error_solution are wrong.
void aux_check_inputs(const LinParamSys &self, const Zonotope &V, const alg::LinParamReach &alg) {
    validate_options(std::get<alg::LinParamStandard>(alg));
    if (!(V.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "V must be of the dimension " +
                                                 std::to_string(self.dim()) + ", got " +
                                                 std::to_string(V.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope LinParamSys::error_solution(const Zonotope &V, const alg::LinParamReach &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, V, alg);
    }

    // 1. the series of the step
    const auto &a = std::get<alg::LinParamStandard>(alg);
    const LinParamSeries series =
        priv_mapping_matrix(*this, a.time_step, a.taylor_terms, a.intermediate_terms);
    // 2. its integral over V
    return priv_error_solution(series, V, a.time_step);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
