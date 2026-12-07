// factor_polytope_of - the factor polytope of the data of a constrained zonotope
//
// The polytope {x | A x = b} of the equalities on the factors, without inequality rows. The data
// c, G, A, b are checked against each other.
//
// Syntax:
//           P = ConZonotope::factor_polytope_of(c, G, A, b);
//
// Inputs:
//           c - center (batch..., n)
//           G - generators (batch..., m, n), one per row
//           A - constraint matrix (batch..., p, m)
//           b - constraint offset (batch..., p)
//
// Outputs:
//           P - the polytope {x | A x = b} of the factors
//
// See also: ConZonotope::factor_polytope, ConZonotope::ConZonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of ConZonotope, split from con_zonotope.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cont_set/con_zonotope/private/priv_check_data.h"
#include "cont_set/con_zonotope/private/priv_finite.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "global/blocks.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::factor_polytope_of are wrong.
void aux_check_inputs(const Tensor &c, const Tensor &G, const Tensor &A, const Tensor &b) {
    // the checks of the data, which an operation's own sets skip
    priv_check_data(c, G, A, b);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// the factor polytope {x | A x = b} of checked data: the equalities, no inequality rows
Polytope ConZonotope::factor_polytope_of(const Tensor &c, const Tensor &G, Tensor A, Tensor b) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c, G, A, b);
    }

    // 1. the equalities
    return Polytope::equalities(std::move(A), std::move(b));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
