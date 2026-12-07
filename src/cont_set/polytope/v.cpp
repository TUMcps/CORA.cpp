// v - the vertices of a polytope that holds them
//
// The vertex form must be held: a polytope given by halfspaces has no stored vertices
// (Error::special_error), and vertices() computes them.
//
// Syntax:
//           V = P.v();
//
// Inputs:
//           P - polytope of dimension n that holds its vertices
//
// Outputs:
//           V - the vertices (..., N, n), one per row
//
// See also: polytope, vertices

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Polytope, split from polytope.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <string>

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
