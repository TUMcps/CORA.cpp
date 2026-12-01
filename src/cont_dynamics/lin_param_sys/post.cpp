// post - the step after the last one of reach of a linear parametric system, as CORA's post
//
// The set over the previous step and, if it is computed, the set at its end are mapped by
// M1 + M2 of the step's mappings and get the input solution Rinput; both are reduced. CORA's
// branch for an input that changes every step (uTransVec) is not ported.
//
// Syntax:
//           LinParamStep Rnext = sys.post(R, alg);
//
// Inputs:
//           R - a step of init_reach or post
//           alg - alg::LinParamStandard, the one of init_reach
//
// Outputs:
//           Rnext - the sets of the next step, with the same mappings
//
// See also: init_reach, reach

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/lin_param_sys/private/priv.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

LinParamStep LinParamSys::post(const LinParamStep &R, const alg::LinParamReach &alg) const {
    detail::InputChecks checks; // ---
    const auto &a = std::get<alg::LinParamStandard>(alg);
    if (checks.on()) a.validate();
    // the step must be one of this system
    CORA_CHECK(R.time_interval.dim() == dim() && R.mappings.mapping.center().size(-2) == dim(),
               Error::dimension_mismatch, [&] {
                   return "post: the step must be of the dimension " + std::to_string(dim()) +
                          ", got " + std::to_string(R.time_interval.dim());
               });
    // end of input checks ---

    return priv_next_step(R, a);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
