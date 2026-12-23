// post - the step after a step of reach of a linear parametric system
//
// The set over the previous step and, if it was computed, the set at its end are mapped by M1 + M2
// of the step's mappings and get the input solution; both are reduced to zonotope_order. An input
// that changes at every step (a nominal input per step) is not supported. Raises
// Error::dimension_mismatch if R is not of dimension n, Error::wrong_value for an invalid option.
//
// Syntax:
//           LinParamStep Rnext = sys.post(R, alg);
//
// Inputs:
//           sys - a linear parametric system
//           R - a step of init_reach or post, of dimension n
//           alg - alg::LinParamStandard, the options of init_reach
//
// Outputs:
//           Rnext.time_interval - the set over the next step
//           Rnext.time_point - the set at its end, if R has one
//           Rnext.mappings - the mappings of R, unchanged
//
// See also: init_reach, reach

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/algorithms/lin_param_reach.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "dynamics/lin_param_sys/private/priv.h"
#include "dynamics/lin_param_sys/private/priv_one_param.h"

#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinParamSys::post are wrong.
void aux_check_inputs(const LinParamSys &self, const LinParamStep &R,
                      const alg::LinParamReach &alg) {
    validate_options(std::get<alg::LinParamStandard>(alg));
    // the step must be one of this system
    if (!(R.time_interval.dim() == self.dim() &&
          R.mappings.mapping.center().size(-2) == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the step must be of the dimension " +
                                                 std::to_string(self.dim()) + ", got " +
                                                 std::to_string(R.time_interval.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinParamStep LinParamSys::post(const LinParamStep &R, const alg::LinParamReach &alg) const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(*this, R, alg);
    }

    // 1. the algorithm of the standard form
    const auto &a = std::get<alg::LinParamStandard>(alg);
    // 2. the next step: of one constant parameter, or with the mappings of the step
    return R.mappings.one_param ? priv_one_param_next(R, a) : priv_next_step(R, a);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
