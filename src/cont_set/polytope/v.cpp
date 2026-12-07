// v - the V of Polytope
//
// Syntax:
//           res = P.v();
//
// Inputs:
//           -
//
// Outputs:
//           res - a Tensor
//
// See also: polytope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Polytope, split from polytope.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "global/blocks.h"
#include "global/format.h"

#include <cmath>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::V are wrong.
void aux_check_inputs(const Polytope &self) {
    if (!(self.is_v_rep())) {
        CORA_FAIL(Error::special_error, std::string("The vertex representation is not available. "
                                                    "Call the function 'vertices'."));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

const Tensor &Polytope::V() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the vertices
    return V_;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
